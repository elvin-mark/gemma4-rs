//! Compiled JSON Schema arena representation and compiler.

use std::collections::BTreeMap;

use super::{ResponseFormat, MAX_JSON_DEPTH};
use crate::error::{Error, Result};
use crate::formats::json::JsonValue;

// ============================================================================
// Compiled JSON Schema Arena
// ============================================================================

pub(super) type SchemaId = usize;

#[derive(Debug, Clone)]
pub(super) struct ObjectSchema {
    /// Declared properties in deterministic order: `(json_escaped_key_with_quotes, raw_name, schema_id)`.
    pub(super) properties: Vec<(Vec<u8>, String, SchemaId)>,
    /// Indices into `properties` that are required.
    pub(super) required_indices: Vec<usize>,
    /// `None` => `additionalProperties: false`, `Some(id)` => allowed with schema `id`.
    pub(super) additional: Option<SchemaId>,
}

#[derive(Debug, Clone)]
pub(super) enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String {
        min_len: usize,
        max_len: Option<usize>,
    },
    /// Exact serialized JSON literal (used for `const`).
    Literal(Vec<u8>),
    /// Set of exact serialized JSON literals (used for `enum`), tracked in a single parse thread.
    Enum(Vec<Vec<u8>>),
    Array {
        items: SchemaId,
        min_items: usize,
        max_items: Option<usize>,
    },
    Object(ObjectSchema),
    /// Disjunction (`anyOf`, `oneOf`, `enum`, or multi-type `["string", "null"]`).
    Union(Vec<SchemaId>),
}

#[derive(Debug, Clone)]
pub struct CompiledSchema {
    pub(super) nodes: Vec<SchemaNode>,
    pub(super) root: SchemaId,
    pub(super) any_obj_id: SchemaId,
    pub(super) any_arr_id: SchemaId,
}

impl CompiledSchema {
    pub fn from_response_format(fmt: &ResponseFormat) -> Result<Self> {
        match fmt {
            ResponseFormat::JsonObject => {
                let b = SchemaBuilder::new(&JsonValue::Null);
                let root = b.any_obj_id;
                Ok(CompiledSchema {
                    nodes: b.nodes,
                    root,
                    any_obj_id: b.any_obj_id,
                    any_arr_id: b.any_arr_id,
                })
            }
            ResponseFormat::JsonSchema(schema) => Self::from_json_schema(schema),
        }
    }

    pub fn from_json_schema(schema: &JsonValue) -> Result<Self> {
        let mut b = SchemaBuilder::new(schema);
        let root = b.compile(schema, 0)?;
        Ok(CompiledSchema {
            nodes: b.nodes,
            root,
            any_obj_id: b.any_obj_id,
            any_arr_id: b.any_arr_id,
        })
    }
}

pub(super) struct SchemaBuilder<'a> {
    pub(super) root_doc: &'a JsonValue,
    pub(super) nodes: Vec<SchemaNode>,
    pub(super) any_id: SchemaId,
    pub(super) any_obj_id: SchemaId,
    pub(super) any_arr_id: SchemaId,
    pub(super) refs: BTreeMap<String, SchemaId>,
}

impl<'a> SchemaBuilder<'a> {
    pub(super) fn new(root_doc: &'a JsonValue) -> Self {
        let nodes = vec![
            SchemaNode::Any, // 0: any_id
            SchemaNode::Object(ObjectSchema {
                properties: Vec::new(),
                required_indices: Vec::new(),
                additional: Some(0),
            }), // 1: any_obj_id
            SchemaNode::Array {
                items: 0,
                min_items: 0,
                max_items: None,
            }, // 2: any_arr_id
        ];
        Self {
            root_doc,
            nodes,
            any_id: 0,
            any_obj_id: 1,
            any_arr_id: 2,
            refs: BTreeMap::new(),
        }
    }

    pub(super) fn push(&mut self, node: SchemaNode) -> SchemaId {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    pub(super) fn resolve_ref(&self, pointer: &str) -> Result<&'a JsonValue> {
        let rel = pointer.strip_prefix("#/").ok_or_else(|| {
            Error::InvalidArg(format!(
                "only local JSON pointer $ref ('#/...') is supported, got '{pointer}'"
            ))
        })?;
        let mut cur = self.root_doc;
        for part in rel.split('/') {
            let unescaped = part.replace("~1", "/").replace("~0", "~");
            cur = cur
                .get(&unescaped)
                .ok_or_else(|| Error::InvalidArg(format!("unresolved $ref '{pointer}'")))?;
        }
        Ok(cur)
    }

    pub(super) fn compile(&mut self, schema: &'a JsonValue, depth: usize) -> Result<SchemaId> {
        if depth > MAX_JSON_DEPTH {
            return Err(Error::InvalidArg(
                "JSON schema exceeds maximum depth".into(),
            ));
        }
        match schema {
            JsonValue::Bool(true) => return Ok(self.any_id),
            JsonValue::Bool(false) => return Ok(self.push(SchemaNode::Union(Vec::new()))),
            JsonValue::Object(_) => {}
            _ => {
                return Err(Error::InvalidArg(
                    "JSON schema must be an object or boolean".into(),
                ))
            }
        }

        // $ref
        if let Some(ref_str) = schema.get("$ref").and_then(|v| v.as_str()) {
            if let Some(&id) = self.refs.get(ref_str) {
                return Ok(id);
            }
            // Reserve slot first so recursive $refs resolve cleanly
            let slot = self.push(SchemaNode::Any);
            self.refs.insert(ref_str.to_string(), slot);
            let target = self.resolve_ref(ref_str)?;
            let compiled = self.compile(target, depth + 1)?;
            self.nodes[slot] = self.nodes[compiled].clone();
            return Ok(slot);
        }

        // const
        if let Some(cval) = schema.get("const") {
            return Ok(self.push(SchemaNode::Literal(cval.to_json_string().into_bytes())));
        }

        // enum
        if let Some(arr) = schema.get("enum").and_then(|v| v.as_array()) {
            let lits: Vec<Vec<u8>> = arr
                .iter()
                .map(|item| item.to_json_string().into_bytes())
                .collect();
            return Ok(if lits.len() == 1 {
                self.push(SchemaNode::Literal(lits.into_iter().next().unwrap()))
            } else {
                self.push(SchemaNode::Enum(lits))
            });
        }

        // anyOf / oneOf
        if let Some(arr) = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(|v| v.as_array())
        {
            let mut alts = Vec::with_capacity(arr.len());
            for sub in arr {
                alts.push(self.compile(sub, depth + 1)?);
            }
            return Ok(if alts.len() == 1 {
                alts[0]
            } else {
                self.push(SchemaNode::Union(alts))
            });
        }

        // type (string or array of strings)
        if let Some(tval) = schema.get("type") {
            match tval {
                JsonValue::String(t) => return self.compile_typed(t, schema, depth),
                JsonValue::Array(types) => {
                    let mut alts = Vec::with_capacity(types.len());
                    for t in types {
                        if let Some(ts) = t.as_str() {
                            alts.push(self.compile_typed(ts, schema, depth)?);
                        }
                    }
                    return Ok(if alts.len() == 1 {
                        alts[0]
                    } else {
                        self.push(SchemaNode::Union(alts))
                    });
                }
                _ => {}
            }
        }

        // Infer object or array if properties/items present without explicit `type`
        if schema.get("properties").is_some() || schema.get("required").is_some() {
            return self.compile_typed("object", schema, depth);
        }
        if schema.get("items").is_some() {
            return self.compile_typed("array", schema, depth);
        }

        Ok(self.any_id)
    }

    pub(super) fn compile_typed(
        &mut self,
        ty: &str,
        schema: &'a JsonValue,
        depth: usize,
    ) -> Result<SchemaId> {
        match ty {
            "null" => Ok(self.push(SchemaNode::Null)),
            "boolean" => Ok(self.push(SchemaNode::Bool)),
            "integer" => Ok(self.push(SchemaNode::Integer)),
            "number" => Ok(self.push(SchemaNode::Number)),
            "string" => {
                let min_len = schema
                    .get("minLength")
                    .and_then(|v| v.as_usize())
                    .unwrap_or(0);
                let max_len = schema.get("maxLength").and_then(|v| v.as_usize());
                Ok(self.push(SchemaNode::String { min_len, max_len }))
            }
            "array" => {
                let items = match schema.get("items") {
                    Some(sub) => self.compile(sub, depth + 1)?,
                    None => self.any_id,
                };
                let min_items = schema
                    .get("minItems")
                    .and_then(|v| v.as_usize())
                    .unwrap_or(0);
                let max_items = schema.get("maxItems").and_then(|v| v.as_usize());
                Ok(self.push(SchemaNode::Array {
                    items,
                    min_items,
                    max_items,
                }))
            }
            "object" => {
                let mut properties = Vec::new();
                if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
                    for (name, sub) in props {
                        let sub_id = self.compile(sub, depth + 1)?;
                        let quoted = JsonValue::String(name.clone())
                            .to_json_string()
                            .into_bytes();
                        properties.push((quoted, name.clone(), sub_id));
                    }
                }
                let mut required_indices = Vec::new();
                if let Some(req_arr) = schema.get("required").and_then(|v| v.as_array()) {
                    for r in req_arr {
                        if let Some(rname) = r.as_str() {
                            if let Some(idx) = properties.iter().position(|(_, n, _)| n == rname) {
                                if !required_indices.contains(&idx) {
                                    required_indices.push(idx);
                                }
                            } else {
                                // Required key not listed in properties -> allow Any value for it
                                let idx = properties.len();
                                let quoted = JsonValue::String(rname.to_string())
                                    .to_json_string()
                                    .into_bytes();
                                properties.push((quoted, rname.to_string(), self.any_id));
                                required_indices.push(idx);
                            }
                        }
                    }
                }
                let additional = match schema.get("additionalProperties") {
                    Some(JsonValue::Bool(false)) => None,
                    Some(JsonValue::Bool(true)) | None => Some(self.any_id),
                    Some(sub @ JsonValue::Object(_)) => Some(self.compile(sub, depth + 1)?),
                    _ => Some(self.any_id),
                };
                Ok(self.push(SchemaNode::Object(ObjectSchema {
                    properties,
                    required_indices,
                    additional,
                })))
            }
            other => Err(Error::InvalidArg(format!(
                "unsupported JSON schema type '{other}'"
            ))),
        }
    }
}
