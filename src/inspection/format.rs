use std::{collections::BTreeMap, fmt::Write, str::{FromStr, SplitAsciiWhitespace}};

use crate::{barrier::RememberedEdge, Config, Error, Generation, Handle, Location, ObjectInfo, Result};

use super::{
    ConditionalEventImage, ConditionalImage, EventImage, ObjectImage, PinImage, RootImage,
    ScopeImage, Snapshot, WeakImage,
};

const MAGIC: &str = "HEAPFUSE/1";
const HEX: &[u8; 16] = b"0123456789abcdef";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodeLimits {
    pub input_bytes: usize,
    pub capacity: usize,
    pub records: usize,
    pub edge_slots: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            input_bytes: 64 * 1024 * 1024,
            capacity: 16 * 1024 * 1024,
            records: 1_000_000,
            edge_slots: 1_000_000,
        }
    }
}

fn display_option<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map(|value| value.to_string()).unwrap_or_else(|| "-".into())
}

fn encode_hex(output: &mut String, bytes: &[u8]) {
    for &byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 15) as usize] as char);
    }
}

pub fn encode_snapshot(snapshot: &Snapshot) -> String {
    let mut output = String::new();
    writeln!(
        output,
        "{MAGIC} {} {} {} {} {}",
        snapshot.config.capacity,
        snapshot.config.promotion_age,
        snapshot.config.max_edge_slots,
        snapshot.revision,
        snapshot.collection
    ).unwrap();
    for (&handle, object) in &snapshot.objects {
        let location = object.info.location;
        let generation = match object.info.generation {
            Generation::Young => "Y",
            Generation::Old => "O",
        };
        write!(
            output,
            "O {handle} {} {} {} {generation} {} {} ",
            location.offset,
            location.size,
            location.alignment,
            object.info.age,
            object.info.edge_slots
        ).unwrap();
        encode_hex(&mut output, &object.bytes);
        for &target in &object.edges {
            write!(output, " {}", display_option(target)).unwrap();
        }
        output.push('\n');
    }
    for root in &snapshot.roots {
        writeln!(output, "R {} {} {}", root.id, root.target, display_option(root.scope)).unwrap();
    }
    for scope in &snapshot.scopes {
        writeln!(
            output,
            "S {} {} {} {}",
            scope.id,
            display_option(scope.parent),
            scope.direct_roots,
            scope.direct_children
        ).unwrap();
    }
    for pin in &snapshot.pins {
        writeln!(
            output,
            "P {} {} {} {} {}",
            pin.id,
            pin.target,
            pin.location.offset,
            pin.location.size,
            pin.location.alignment
        ).unwrap();
    }
    for entry in &snapshot.weak {
        writeln!(output, "W {} {}", entry.id, display_option(entry.target)).unwrap();
    }
    for conditional in &snapshot.conditionals {
        writeln!(
            output,
            "C {} {} {} {}",
            conditional.id,
            conditional.holder,
            conditional.key,
            display_option(conditional.value)
        )
        .unwrap();
    }
    for event in &snapshot.events {
        writeln!(output, "E {} {} {}", event.id, event.former_target, event.collection).unwrap();
    }
    for event in &snapshot.conditional_events {
        writeln!(
            output,
            "CE {} {} {} {} {}",
            event.id, event.collection, event.holder, event.key, event.value
        )
        .unwrap();
    }
    for edge in &snapshot.remembered {
        writeln!(output, "M {} {} {}", edge.source, edge.slot, edge.target).unwrap();
    }
    for gap in &snapshot.free {
        writeln!(output, "F {} {}", gap.start, gap.end).unwrap();
    }
    output
}

fn invalid(line: usize, message: impl Into<String>) -> Error {
    Error::InvalidSnapshot { line, message: message.into() }
}

struct Line<'a> {
    number: usize,
    fields: SplitAsciiWhitespace<'a>,
}

impl<'a> Line<'a> {
    fn new(number: usize, contents: &'a str) -> Self {
        Self { number, fields: contents.split_ascii_whitespace() }
    }

    fn error(&self, message: impl Into<String>) -> Error {
        invalid(self.number, message)
    }

    fn token(&mut self, name: &str) -> Result<&'a str> {
        self.fields.next().ok_or_else(|| self.error(format!("missing {name}")))
    }

    fn read<T: FromStr>(&mut self, name: &str) -> Result<T> {
        self.token(name)?.parse().map_err(|_| self.error(format!("invalid {name}")))
    }

    fn optional<T: FromStr>(&mut self, name: &str) -> Result<Option<T>> {
        let token = self.token(name)?;
        if token == "-" {
            Ok(None)
        } else {
            token.parse().map(Some).map_err(|_| self.error(format!("invalid {name}")))
        }
    }

    fn extent(&mut self) -> Result<Location> {
        Ok(Location {
            offset: self.read("offset")?,
            size: self.read("size")?,
            alignment: self.read("alignment")?,
        })
    }

    fn end(&mut self) -> Result<()> {
        if self.fields.next().is_some() {
            return Err(self.error("unexpected trailing field"));
        }
        Ok(())
    }
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn decode_byte(pair: &[u8]) -> Option<u8> {
    Some(hex_digit(pair[0])? * 16 + hex_digit(pair[1])?)
}

struct Decoder {
    snapshot: Snapshot,
    limits: DecodeLimits,
    occupied_bytes: usize,
    edges: usize,
}

impl Decoder {
    fn from_header(header: &mut Line<'_>, limits: DecodeLimits) -> Result<Self> {
        if header.token("format version")? != MAGIC {
            return Err(header.error("unsupported format version"));
        }
        let config = Config {
            capacity: header.read("capacity")?,
            promotion_age: header.read("promotion age")?,
            max_edge_slots: header.read("maximum edge slots")?,
        };
        config.validate().map_err(|error| header.error(error.to_string()))?;
        if config.capacity > limits.capacity {
            return Err(header.error("capacity limit exceeded"));
        }
        let revision = header.read("revision")?;
        let collection = header.read("collection number")?;
        header.end()?;
        Ok(Self {
            snapshot: Snapshot {
                config,
                revision,
                collection,
                objects: BTreeMap::new(),
                roots: Vec::new(),
                scopes: Vec::new(),
                pins: Vec::new(),
                weak: Vec::new(),
                events: Vec::new(),
                conditionals: Vec::new(),
                conditional_events: Vec::new(),
                remembered: Vec::new(),
                free: Vec::new(),
            },
            limits,
            occupied_bytes: 0,
            edges: 0,
        })
    }

    fn read_record(&mut self, line: &mut Line<'_>) -> Result<()> {
        match line.token("record type")? {
            "O" => self.object(line)?,
            "R" => self.snapshot.roots.push(RootImage {
                id: line.read("root identity")?,
                target: line.read("target")?,
                scope: line.optional("scope")?,
            }),
            "S" => self.snapshot.scopes.push(ScopeImage {
                id: line.read("scope identity")?,
                parent: line.optional("parent")?,
                direct_roots: line.read("root count")?,
                direct_children: line.read("child count")?,
            }),
            "P" => self.snapshot.pins.push(PinImage {
                id: line.read("pin identity")?,
                target: line.read("target")?,
                location: line.extent()?,
            }),
            "W" => self.snapshot.weak.push(WeakImage {
                id: line.read("weak identity")?,
                target: line.optional("target")?,
            }),
            "C" => self.snapshot.conditionals.push(ConditionalImage {
                id: line.read("conditional identity")?,
                holder: line.read("holder")?,
                key: line.read("key")?,
                value: line.optional("value")?,
            }),
            "E" => self.snapshot.events.push(EventImage {
                id: line.read("weak identity")?,
                former_target: line.read("former target")?,
                collection: line.read("collection number")?,
            }),
            "CE" => self.snapshot.conditional_events.push(ConditionalEventImage {
                id: line.read("conditional identity")?,
                collection: line.read("collection number")?,
                holder: line.read("holder")?,
                key: line.read("key")?,
                value: line.read("value")?,
            }),
            "M" => self.snapshot.remembered.push(RememberedEdge {
                source: line.read("source")?,
                slot: line.read("edge slot")?,
                target: line.read("target")?,
            }),
            "F" => {
                let start = line.read("free start")?;
                let end = line.read("free end")?;
                self.snapshot.free.push(start..end);
            }
            kind => return Err(line.error(format!("unknown record type {kind:?}"))),
        }
        line.end()
    }

    fn object(&mut self, line: &mut Line<'_>) -> Result<()> {
        let handle: Handle = line.read("object identity")?;
        if self.snapshot.objects.contains_key(&handle) {
            return Err(line.error(format!("duplicate object {handle}")));
        }
        let location = line.extent()?;
        let generation = match line.token("generation")? {
            "Y" => Generation::Young,
            "O" => Generation::Old,
            _ => return Err(line.error("invalid generation")),
        };
        let age = line.read("object age")?;
        let edge_slots: usize = line.read("edge count")?;
        self.occupied_bytes = self.occupied_bytes.checked_add(location.size)
            .filter(|size| *size <= self.snapshot.config.capacity)
            .ok_or_else(|| line.error("object bytes exceed capacity"))?;
        self.edges = self.edges.checked_add(edge_slots).filter(|size| *size <= self.limits.edge_slots)
            .ok_or_else(|| line.error("total edge slot limit exceeded"))?;
        if edge_slots > self.snapshot.config.max_edge_slots {
            return Err(line.error("object edge count exceeds configuration"));
        }
        let hex = line.token("payload")?;
        if location.size == 0 || location.size.checked_mul(2) != Some(hex.len()) {
            return Err(line.error("hex payload length differs from extent"));
        }
        let bytes = hex.as_bytes().chunks_exact(2).map(decode_byte).collect::<Option<Vec<_>>>()
            .ok_or_else(|| line.error("invalid hexadecimal payload"))?;
        let mut edges = Vec::new();
        for _ in 0..edge_slots {
            edges.push(line.optional("target")?);
        }
        self.snapshot.objects.insert(handle, ObjectImage {
            info: ObjectInfo { handle, location, generation, age, edge_slots },
            bytes,
            edges,
        });
        Ok(())
    }
}

/// Decode a diagnostic image and check its graph, layout, and related indexes.
/// This format is for observation; decoding never installs data into a heap.
pub fn decode_snapshot(input: &str, limits: DecodeLimits) -> Result<Snapshot> {
    if input.len() > limits.input_bytes {
        return Err(invalid(1, "input byte limit exceeded"));
    }
    let mut lines = input.lines();
    let header = lines.next().ok_or_else(|| invalid(1, "missing header"))?;
    let mut decoder = Decoder::from_header(&mut Line::new(1, header), limits)?;
    for (index, contents) in lines.enumerate() {
        let number = index + 2;
        if index >= limits.records {
            return Err(invalid(number, "record limit exceeded"));
        }
        decoder.read_record(&mut Line::new(number, contents))?;
    }
    let errors = decoder.snapshot.invariants();
    if !errors.is_empty() {
        return Err(invalid(1, errors.join("; ")));
    }
    Ok(decoder.snapshot)
}

