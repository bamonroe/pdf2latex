# pdf2latex

Reconstruct academic papers from PDFs, especially scans. The goal is two outputs: a faithful, searchable PDF with vector text, equations, and graphics wherever possible, and editable LaTeX that an AI can read as structured source. The LaTeX should compile into the reconstructed PDF; it need not match the author's original source.

There is no converter to build or run yet. See [the architecture](docs/architecture.md) for the proposed pipeline and [the task list](TODO.toml) for planned work.

## Project task tracker

From the root of a Git checkout, use Bash and Python 3 to run:

```sh
scripts/todo.sh list
scripts/todo.sh validate
scripts/todo.sh stats
```

See [CLAUDE.md](CLAUDE.md) for the documentation map and working practices.
