# Security policy

## Supported versions

Only the latest release receives fixes. Before 1.0, that means the latest `0.x` version.

## Reporting a vulnerability

Please do not open a public issue. Report it privately through GitHub
([Security > Report a vulnerability](https://github.com/gventino/kiroshi/security/advisories/new)) or by email
to g.ventinos@gmail.com, with the version, a description and, if you can, a small example that shows it.

You will get an answer within a week. Once a fix is released, the advisory is published with credit to you,
unless you prefer otherwise.

## Scope

kiroshi runs the code and reads the files you give it. In particular:

- **Specs** (`PipelineSpec`, `MachineSpec`) can name any importable function (`package.module:function`) and
  call it. Load specs only from sources you trust, as you would a Python script.
- **`DiskCache`** stores pickled frames. Do not point it at a folder that others can write to.
- **Images and videos** are decoded by OpenCV and imageio; vulnerabilities in those decoders are theirs, but
  we will raise the minimum versions when they matter.
