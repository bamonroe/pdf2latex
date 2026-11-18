# pdf2latex

Convert PDFs—primarily academic papers, including scans—into editable LaTeX. The goal is to reproduce the paper as closely as possible: the same words and equations, in the same places on the page, with plots redrawn in native LaTeX where the source supports it.

There is no converter to build or run yet. See [the architecture](docs/architecture.md) for the proposed pipeline and [the task list](TODO.toml) for planned work.

## Project task tracker

From the root of a Git checkout, use Bash and Python 3 to run:

```sh
scripts/todo.sh list
scripts/todo.sh validate
scripts/todo.sh stats
```

See [CLAUDE.md](CLAUDE.md) for the documentation map and working practices.
