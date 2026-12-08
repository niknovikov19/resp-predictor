When you start working on a request, print exactly this line:
`AGENTS.md loaded`

## General principles

- Be concise.
- Exploratory project, not production-level. Simplicity is a priority. Use moderate guardrailing. Most of the code should do actual work, not check edge cases.
- Nested calls only when they reduce code duplication. Code should be easy to read.

## Naming

- Follow existing naming conventions.
- Name values for what they represent. E.g. `sampled_y` for output value drawn during sampling and `x_dim_name` for the name of dimension plotted on x-axis.
- Give functions names that describe the operation, such as `build_grid_coords()` and `pack_xw_features()`.
- Avoid excessively long names. Use established notation, abbreviations and acronyms where useful.
- Keep domain terms consistent across code, settings, comments and outputs.
- Avoid grammatical ambiguity in names. Choose word forms and word order that make the intended meaning and relationships between components unambiguous.

## Formatting

- Maintain a balance between compact formatting and one-entry-per-line formatting for function arguments, dictionary entries and similar structures.
- Group related arguments on the same line when the signature is easy to scan. Give arguments their own lines when this improves readability or helps associate comments with the corresponding values.
- When initializing numeric constants with integer values, use `10` instead of `10.0`.
- Use double quotes in docstrings and long f-strings with dictionary items referenced by keys. Use single quotes in most other cases.

## Function interfaces

- Annotate reusable functions where argument or return types convey useful information. Skip obvious scalar types such as `int` or `str`. Type hints are optional for simple local helpers.
- Put shape comments beside arguments or return annotations when dimensions or order matter. Use the dimension names of the data, such as `(sample, channel)`.
- For complex returns, add a short comment near the return describing its fields and their dimensions.

```python
def pack_xw_features(
        samples: xr.Dataset  # x and w: (sample, channel)
    ) -> xr.DataArray:  # (sample, feature), inputs followed by weights
    """Pack inputs and weights into a labeled feature array. """
    ...
```

## Docstrings and comments

- Functions should have one-line docstrings, with one space after the trailing dot. No need for full documentation.
- Use the docstring to explain what the function computes and what its inputs or results represent when that is unclear.
- Before important code blocks, add one-line comments using the style `# Comment`: one space, capital letter, no trailing dot.
- Ideally, a comment refers to the following block ending at the first empty line. An empty line separates blocks.
- Explain the main code blocks, meaningful stages, and why an operation order or condition matters. Better comment than not.
- For short functions fully explained by their docstrings, additional block comments are unnecessary.

## Parameter management

- Keep parameter passing and initialization consistent across analogous components.
- Assign responsibility for parameter defaults to a single appropriate level.
- Reuse suitable parameter types rather than introducing redundant ones.

## Architecture

- Avoid wrappers and classes that introduce complexity without adding meaningful state or behavior.
- Separate computation, visualization and persistence when they have distinct responsibilities.
- Keep reusable computational logic importable from scripts and notebooks.

## Design discussions

- Start with the main objects, data formats and order of operations. Identify the functions and data they exchange before discussing implementation details or notebook usage.
- Use consistent terminology, explicitly identify the entities being discussed, and avoid metonymies and internal jargon.
