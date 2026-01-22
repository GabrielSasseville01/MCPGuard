# VS Code Configuration

This directory contains VS Code configuration files that enforce consistent code formatting and linting across the team.

## Files

- **`settings.json`** - Editor settings, formatter configuration, and tool settings
- **`extensions.json`** - Recommended and unwanted extensions
- **`tasks.json`** - Makefile integration tasks

## Quick Start

### Option 1: Use Workspace File (Recommended)

```bash
code ai-research-project.code-workspace
```

This is the **recommended** way to open the project. The workspace file includes all settings from this directory plus additional configuration.

### Option 2: Open Folder Directly

```bash
code .
```

This uses the settings in this `.vscode/` directory. Works fine, but workspace file is preferred.

## What You Get

### Automatic Formatting on Save ✅

When you save any Python file:
1. **Black** formats the code (88 character line length)
2. **isort** organizes imports (Black-compatible)
3. Trailing whitespace removed
4. Final newline added

### Real-time Type Checking ✅

- **mypy** runs in the background
- Type errors appear in Problems panel
- Uses configuration from `pyproject.toml`

### Integrated Tasks ✅

Run Makefile commands from VS Code:
- `Ctrl+Shift+B` - Run all checks (`make check`)
- `Ctrl+Shift+P` → "Tasks: Run Task" - See all available tasks

## Required Extensions

Install these extensions for auto-formatting to work:

1. **ms-python.python** - Python language support
2. **ms-python.vscode-pylance** - IntelliSense
3. **ms-python.black-formatter** - Black formatter ⚠️ REQUIRED
4. **ms-python.isort** - Import sorting ⚠️ REQUIRED
5. **ms-python.mypy-type-checker** - Type checking ⚠️ REQUIRED

VS Code will prompt you to install these when you open the project.

## Settings Alignment

All settings match `pyproject.toml` and the CI/CD pipeline:

| Tool | Setting | Value |
|------|---------|-------|
| Black | Line length | 88 |
| Black | Target version | Python 3.12 |
| isort | Profile | black |
| isort | Line length | 88 |
| mypy | Config file | pyproject.toml |

**Result:** Format on save = `make format` = CI/CD checks ✅

## Troubleshooting

### Format on Save Not Working

1. Check that required extensions are installed
2. Verify Python interpreter is set to `.venv/bin/python`
3. Reload VS Code: `Ctrl+Shift+P` → "Developer: Reload Window"

### Extensions Using Wrong Python

1. `Ctrl+Shift+P` → "Python: Select Interpreter"
2. Choose `.venv/bin/python`

### Type Checking Not Showing Errors

1. Install mypy: `make install-dev`
2. Reload VS Code

## Documentation

- **[VSCODE_SETUP.md](../VSCODE_SETUP.md)** - Complete setup guide
- **[VSCODE_CONFIGURATION_SUMMARY.md](../VSCODE_CONFIGURATION_SUMMARY.md)** - Configuration details
- **[README.md](../README.md)** - Project documentation

## Customization

To customize settings for your team:

1. Edit the files in this directory
2. Commit changes to version control
3. Team members get updates automatically

**Note:** The workspace file (`ai-research-project.code-workspace`) takes precedence over these files when opened.

