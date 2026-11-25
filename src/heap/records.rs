use std::collections::{BTreeMap, BTreeSet};

use crate::barrier::{Batch, MutationReceipt};
use crate::{Allocation, Error, Handle, Result, Runtime};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FieldKind {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I16,
    I32,
    I64,
    Bytes(usize),
}

impl FieldKind {
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 => 4,
            Self::U64 | Self::I64 => 8,
            Self::Bytes(size) => size,
        }
    }

    fn alignment(self) -> usize {
        match self {
            Self::Bytes(_) => 1,
            other => other.size(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteOrder {
    Little,
    Big,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Value {
    Bool(bool),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    I16(i16),
    I32(i32),
    I64(i64),
    Bytes(Vec<u8>),
}

impl Value {
    pub fn kind(&self) -> FieldKind {
        match self {
            Self::Bool(_) => FieldKind::Bool,
            Self::U8(_) => FieldKind::U8,
            Self::U16(_) => FieldKind::U16,
            Self::U32(_) => FieldKind::U32,
            Self::U64(_) => FieldKind::U64,
            Self::I16(_) => FieldKind::I16,
            Self::I32(_) => FieldKind::I32,
            Self::I64(_) => FieldKind::I64,
            Self::Bytes(bytes) => FieldKind::Bytes(bytes.len()),
        }
    }

    fn encode(&self, order: ByteOrder) -> Vec<u8> {
        macro_rules! ordered {
            ($value:expr) => {
                match order {
                    ByteOrder::Little => $value.to_le_bytes().to_vec(),
                    ByteOrder::Big => $value.to_be_bytes().to_vec(),
                }
            };
        }

        match self {
            Self::Bool(value) => vec![u8::from(*value)],
            Self::U8(value) => vec![*value],
            Self::U16(value) => ordered!(value),
            Self::U32(value) => ordered!(value),
            Self::U64(value) => ordered!(value),
            Self::I16(value) => ordered!(value),
            Self::I32(value) => ordered!(value),
            Self::I64(value) => ordered!(value),
            Self::Bytes(bytes) => bytes.clone(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Field {
    pub name: String,
    pub offset: usize,
    pub kind: FieldKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Record {
    handle: Handle,
}

impl Record {
    pub fn handle(self) -> Handle {
        self.handle
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordLayout {
    order: ByteOrder,
    size: usize,
    alignment: usize,
    edge_slots: usize,
    fields: BTreeMap<String, Field>,
}

impl RecordLayout {
    /// Build a naturally aligned layout in declaration order. Reference
    /// slots live in the heap's strong edge table and have their own numbering.
    pub fn new(
        order: ByteOrder,
        fields: impl IntoIterator<Item = (String, FieldKind)>,
        edge_slots: usize,
    ) -> Result<Self> {
        use super::ranges::align_up;

        let mut next = 0;
        let mut alignment = 1;
        let mut indexed = BTreeMap::new();
        for (name, kind) in fields {
            if name.is_empty() || kind.size() == 0 {
                return Err(Error::InvalidConfig("record fields require a name and nonzero width"));
            }
            let field_alignment = kind.alignment();
            alignment = alignment.max(field_alignment);
            let offset = align_up(next, field_alignment)
                .ok_or(Error::InvalidConfig("record field address overflows"))?;
            next = offset.checked_add(kind.size())
                .ok_or(Error::InvalidConfig("record size overflows"))?;
            let field = Field { name: name.clone(), offset, kind };
            if indexed.insert(name, field).is_some() {
                return Err(Error::InvalidConfig("duplicate record field name"));
            }
        }
        let size = align_up(next.max(1), alignment)
            .ok_or(Error::InvalidConfig("record alignment overflows"))?;
        Ok(Self { order, size, alignment, edge_slots, fields: indexed })
    }

    pub fn fields(&self) -> impl Iterator<Item = &Field> {
        self.fields.values()
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn edge_slots(&self) -> usize {
        self.edge_slots
    }

    pub fn field(&self, name: &str) -> Result<&Field> {
        self.fields.get(name).ok_or_else(|| Error::Invariant(format!("unknown record field {name:?}")))
    }

    fn field_bytes(&self, field: &Field, value: &Value) -> Result<Vec<u8>> {
        if field.kind != value.kind() {
            return Err(Error::Invariant(format!(
                "field {:?} expects {:?}, received {:?}",
                field.name, field.kind, value.kind()
            )));
        }
        Ok(value.encode(self.order))
    }

    pub fn allocate(
        &self,
        runtime: &mut Runtime,
        initializer: &[(&str, Value)],
    ) -> Result<Record> {
        if self.size > runtime.config().capacity {
            return Err(Error::OutOfSpace {
                size: self.size,
                alignment: self.alignment,
                free: runtime.space().free,
            });
        }
        let mut bytes = vec![0; self.size];
        let mut names = BTreeSet::new();
        for (name, value) in initializer {
            let field = self.field(name)?;
            if !names.insert(*name) {
                return Err(Error::Invariant(format!("duplicate initializer {name:?}")));
            }
            let encoded = self.field_bytes(field, value)?;
            let end = field.offset + encoded.len();
            bytes[field.offset..end].copy_from_slice(&encoded);
        }
        runtime.allocate(Allocation::new(&bytes, self.edge_slots).aligned(self.alignment))
            .map(|handle| Record { handle })
    }

    /// Attach a caller-known schema to an existing root or weakly held handle.
    /// The runtime checks storage geometry here and scalar encodings on reads.
    pub fn attach(&self, runtime: &Runtime, handle: Handle) -> Result<Record> {
        self.check_geometry(runtime, handle)?;
        Ok(Record { handle })
    }

    fn check_geometry(&self, runtime: &Runtime, handle: Handle) -> Result<()> {
        let info = runtime.object(handle)?;
        if info.location.size != self.size
            || info.location.alignment < self.alignment
            || info.edge_slots != self.edge_slots
        {
            return Err(Error::Invariant(format!("object {handle} has incompatible record geometry")));
        }
        Ok(())
    }

    pub fn read(&self, runtime: &Runtime, record: Record, name: &str) -> Result<Value> {
        self.check_geometry(runtime, record.handle)?;
        let field = self.field(name)?;
        let end = field.offset + field.kind.size();
        let bytes = &runtime.bytes(record.handle)?[field.offset..end];
        self.decode(field, bytes)
    }

    fn decode(&self, field: &Field, bytes: &[u8]) -> Result<Value> {
        macro_rules! decode_integer {
            ($kind:ident, $type:ty) => {{
                let buffer = bytes.try_into().expect("field width matches type");
                let number = match self.order {
                    ByteOrder::Little => <$type>::from_le_bytes(buffer),
                    ByteOrder::Big => <$type>::from_be_bytes(buffer),
                };
                Value::$kind(number)
            }};
        }
        Ok(match field.kind {
            FieldKind::Bool => match bytes[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                _ => return Err(Error::Invariant(format!("field {:?} contains an invalid boolean", field.name))),
            },
            FieldKind::U8 => Value::U8(bytes[0]),
            FieldKind::U16 => decode_integer!(U16, u16),
            FieldKind::U32 => decode_integer!(U32, u32),
            FieldKind::U64 => decode_integer!(U64, u64),
            FieldKind::I16 => decode_integer!(I16, i16),
            FieldKind::I32 => decode_integer!(I32, i32),
            FieldKind::I64 => decode_integer!(I64, i64),
            FieldKind::Bytes(_) => Value::Bytes(bytes.to_vec()),
        })
    }

    pub fn edit(&self, record: Record) -> RecordEdit<'_> {
        RecordEdit { layout: self, record, batch: Batch::new() }
    }
}

pub struct RecordEdit<'a> {
    layout: &'a RecordLayout,
    record: Record,
    batch: Batch,
}

impl RecordEdit<'_> {
    pub fn write(&mut self, name: &str, value: &Value) -> Result<&mut Self> {
        let field = self.layout.field(name)?;
        let bytes = self.layout.field_bytes(field, value)?;
        self.batch.write(self.record.handle, field.offset, bytes);
        Ok(self)
    }

    pub fn expect(&mut self, name: &str, value: &Value) -> Result<&mut Self> {
        let field = self.layout.field(name)?;
        let bytes = self.layout.field_bytes(field, value)?;
        self.batch.compare_bytes(self.record.handle, field.offset, bytes);
        Ok(self)
    }

    pub fn link(&mut self, slot: usize, target: Option<Handle>) -> &mut Self {
        self.batch.link(self.record.handle, slot, target);
        self
    }

    pub fn commit(self, runtime: &mut Runtime) -> Result<MutationReceipt> {
        self.layout.check_geometry(runtime, self.record.handle)?;
        runtime.apply_batch(&self.batch)
    }
}

