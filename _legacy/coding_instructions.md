# Coding instructions

Apply these preferences alongside the existing rules in `AGENTS.md`.

## Naming

- Name values for what they represent. Use an unambiguous qualifier when it clarifies the value’s role or kind, as in `sampled_y` for the output value drawn during sampling and `x_dim_name` for the name of the dimension plotted on the x-axis.
- Give functions names that describe the operation, such as `build_grid_coords()` and `pack_xw_features()`. Use established notation and abbreviations. Keep domain terms consistent across code, settings, comments, and outputs.

## Function interfaces

- Annotate reusable functions where argument or return types convey useful information. Skip obvious scalar types such as `int` or `str`. Type hints are optional for simple local helpers.
- Group related arguments on the same line when the signature is easy to scan. Give arguments their own lines when that helps readers follow the signature or associate comments with the right values.
- Put shape comments beside arguments or return annotations when dimensions or order matter. Use the names the data uses, such as `(sample, channel)`. For a complex return, add a short comment near the return that names its fields and their dimensions.

```python
def pack_xw_features(
        samples: xr.Dataset  # x and w: (sample, channel)
    ) -> xr.DataArray:  # (sample, feature), inputs followed by weights
    """Pack inputs and weights into a labeled feature array. """
    ...
```

## Comments and settings

- Use the one-line docstring to say what the function computes and what the inputs or result represent when that is unclear. Use block comments for meaningful stages and to explain why order or a condition matters.
- Keep parameter passing and initialization consistent across analogous components.
- Assign responsibility for parameter defaults to a single appropriate level.
- Reuse suitable parameter types rather than introducing redundant ones.

## Architecture

- Avoid wrappers and classes that introduce complexity without adding meaningful state or behavior.
- Separate computation, visualization and persistence when they have distinct responsibilities.
- Keep reusable computational logic importable from scripts and notebooks.

## Design discussions

- Start with the main objects, data formats, and the order of operations. Name the functions and data they exchange before discussing implementation details or notebook usage.
- Use consistent terminology, explicitly identify the entities being discussed, and avoid metonymies and internal jargon.
