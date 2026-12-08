//! Format instruction templates, word for word as in LangChain.

/// Python's `JSON_FORMAT_INSTRUCTIONS` (and the identical
/// `_PYDANTIC_FORMAT_INSTRUCTIONS`), with `{schema}` to fill.
pub const JSON_FORMAT_INSTRUCTIONS: &str = r#"The output should be formatted as a JSON instance that conforms to the JSON schema below.

As an example, for the schema {"properties": {"foo": {"title": "Foo", "description": "a list of strings", "type": "array", "items": {"type": "string"}}}, "required": ["foo"]}
the object {"foo": ["bar", "baz"]} is a well-formatted instance of the schema. The object {"properties": {"foo": ["bar", "baz"]}} is not well-formatted.

Here is the output schema:
```
{schema}
```"#;

/// Python's `XML_FORMAT_INSTRUCTIONS`, with `{tags}` to fill.
pub const XML_FORMAT_INSTRUCTIONS: &str = r#"The output should be formatted as a XML file.
1. Output should conform to the tags below.
2. If tags are not given, make them on your own.
3. Remember to always open and close all the tags.

As an example, for the tags ["foo", "bar", "baz"]:
1. String "<foo>
   <bar>
      <baz></baz>
   </bar>
</foo>" is a well-formatted instance of the schema.
2. String "<foo>
   <bar>
   </foo>" is a badly-formatted instance.
3. String "<foo>
   <tag>
   </tag>
</foo>" is a badly-formatted instance.

Here are the output tags:
```
{tags}
```"#;

/// Python's `STRUCTURED_FORMAT_INSTRUCTIONS`, with `{format}` to fill.
pub const STRUCTURED_FORMAT_INSTRUCTIONS: &str = r#"The output should be a markdown code snippet formatted in the following schema, including the leading and trailing "```json" and "```":

```json
{
{format}
}
```"#;

/// Python's `STRUCTURED_FORMAT_SIMPLE_INSTRUCTIONS`, with `{format}` to fill.
pub const STRUCTURED_FORMAT_SIMPLE_INSTRUCTIONS: &str = r#"
```json
{
{format}
}
```
"#;
