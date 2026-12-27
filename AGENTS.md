# Working in this repository

A C++17 implementation of C-GLR and FGL-GLR for point cloud denoising. `README.md` explains the method, the default
parameters and the results. AWLOP and BGA-TV live in the branches `method/awlop` and `method/bga-tv`.

## Rules

- **English.** File names, code, comments, docs and commit messages are in English. Exception: the title of a cited work
  stays in its own language.
- **The default is the method as the thesis describes it.** Anything added stays behind an option, off by default, and is
  listed as an extension in the usage text and the README.
- **Every default value is in the table of the README.** Do not claim to reproduce or improve a published value without a
  comparison.
- **No working notes in Git.** The README states what the code does and how it was measured.
- **`C` means the patch centres.** The bound of the trace of `M` is `trace_bound`.
- **A test must be able to fail.** Break the rule on purpose once and see it go red.
- **No point clouds or meshes in Git.** The models are not ours to redistribute; `data/` is ignored.
- **One method per branch.** A `method/` branch is `main` plus one method; shared code goes to `main` first.

## Check

```sh
cmake -S . -B build && cmake --build build && ctest --test-dir build
agentctl rules --check .   # measures the language rule; agentctl is in the agent-plugins repository
```
