//! Validate the embedded fingerprint schema without external runtime dependencies.
use once_cell::sync::Lazy;
use serde_json::Value;

static SCHEMA: Lazy<Value> = Lazy::new(|| {
    serde_json::from_str(crate::resources::FINGERPRINT_SCHEMA_JSON)
        .expect("valid embedded fingerprint schema")
});

/// Collect schema violations as path-qualified diagnostics.
pub fn validate(value: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    check(value, &SCHEMA, "$", &mut errors);
    errors
}

/// Check the JSON types supported by this schema validator.
fn matches_type(value: &Value, kind: &str) -> bool {
    match kind {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => {
            value.as_i64().is_some()
                || value.as_u64().is_some()
                || value.as_f64().is_some_and(|n| n.fract() == 0.0)
        }
        _ => false,
    }
}

/// Recursively check supported schema keywords, resolving local references from the root.
fn check(value: &Value, schema: &Value, path: &str, errors: &mut Vec<String>) {
    if let Some(reference) = schema["$ref"].as_str() {
        match reference.strip_prefix('#').and_then(|p| SCHEMA.pointer(p)) {
            Some(target) => check(value, target, path, errors),
            None => errors.push(format!("{path}: unresolved schema reference {reference}")),
        }
        return;
    }
    let kind = &schema["type"];
    if !kind.is_null() {
        let valid = kind.as_str().is_some_and(|k| matches_type(value, k))
            || kind.as_array().is_some_and(|a| {
                a.iter()
                    .any(|k| k.as_str().is_some_and(|k| matches_type(value, k)))
            });
        if !valid {
            errors.push(format!("{path}: expected type {kind}"));
            return;
        }
    }
    if let Some(choices) = schema["enum"].as_array() {
        if !choices.contains(value) {
            errors.push(format!("{path}: value outside allowed enum"));
        }
    }
    if let Some(number) = value.as_f64() {
        if schema["minimum"].as_f64().is_some_and(|n| number < n) {
            errors.push(format!("{path}: below minimum"));
        }
        if schema["maximum"].as_f64().is_some_and(|n| number > n) {
            errors.push(format!("{path}: above maximum"));
        }
    }
    if let (Some(s), Some(pattern)) = (value.as_str(), schema["pattern"].as_str()) {
        match regex::Regex::new(pattern) {
            Ok(re) if re.is_match(s) => {}
            _ => errors.push(format!("{path}: does not match pattern {pattern}")),
        }
    }
    // Validate required fields and known or additional properties independently.
    if let Some(object) = value.as_object() {
        if let Some(required) = schema["required"].as_array() {
            for key in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(key) {
                    errors.push(format!("{path}.{key}: required property missing"));
                }
            }
        }
        for (key, item) in object {
            if let Some(property) = schema["properties"].get(key) {
                check(item, property, &format!("{path}.{key}"), errors);
            } else if schema["additionalProperties"] == Value::Bool(false) {
                errors.push(format!("{path}.{key}: additional property not allowed"));
            } else if schema["additionalProperties"].is_object() {
                check(
                    item,
                    &schema["additionalProperties"],
                    &format!("{path}.{key}"),
                    errors,
                );
            }
        }
    }
    if let Some(items) = value.as_array() {
        if schema["items"].is_object() {
            for (index, item) in items.iter().enumerate() {
                check(item, &schema["items"], &format!("{path}[{index}]"), errors);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn embedded_schema_uses_supported_keywords() {
        fn audit(schema: &Value) {
            let Some(fields) = schema.as_object() else { return; };
            for (key, value) in fields {
                match key.as_str() {
                    "$schema" | "$id" | "title" | "description" | "type" | "$ref" | "minimum" | "maximum" | "enum" | "required" | "pattern" => {},
                    "properties" | "definitions" | "$defs" => {
                        for child in value.as_object().expect("schema map").values() { audit(child); }
                    }
                    "items" | "additionalProperties" => audit(value),
                    _ => panic!("unsupported schema keyword: {key}"),
                }
            }
        }
        audit(&SCHEMA);
    }

    #[test]
    fn rejects_invalid_fields() {
        let errors = validate(
            &json!({"schema_version":"bad","profile_id":123,"measurements":{"sentence":{"length_words":{"histogram_p":[1.5]}}},"controls":{"copyright_sensitive":false}}),
        );
        assert!(errors.iter().any(|e| e.contains("schema_version")));
        assert!(errors.iter().any(|e| e.contains("profile_id")));
        assert!(errors.iter().any(|e| e.contains("histogram_p[0]")));
        // Usage guidance lives in the documentation: these flags never fail a fingerprint.
        assert!(!errors.iter().any(|e| e.contains("copyright_sensitive")));
    }

    #[test]
    fn accepts_both_forms_models_write() {
        // Models write these fields as plain strings or as small described objects.
        let shapes = [
            json!({"lexicon":{"synonym_preferences":{"on":"upon"}},"templates":{"syntactic_patterns":["It was not X. It was Y."]}}),
            json!({"lexicon":{"synonym_preferences":[{"prefer":"upon","instead_of":"on"}]},"templates":{"syntactic_patterns":[{"name":"negation","pattern":"It was not X."}]}}),
        ];
        for shape in shapes {
            let errors = validate(&shape);
            assert!(!errors.iter().any(|e| e.starts_with("$.lexicon.") || e.starts_with("$.templates.")), "{errors:?}");
        }
        let errors = validate(&json!({"templates":{"syntactic_patterns":[7]}}));
        assert!(errors.iter().any(|e| e.contains("syntactic_patterns[0]")));
    }
}
