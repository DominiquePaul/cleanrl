# Autocomplete Settings Changes

## Date: February 14, 2026

### Purpose
Disabled all autocomplete and suggestion features in Cursor to facilitate learning by manually copying code.

---

## Settings Changed

All changes were made to: `/Users/dpaul/Library/Application Support/Cursor/User/settings.json`

### 1. General Editor Autocomplete Settings

```json
"editor.suggest.enabled": false,
"editor.parameterHints.enabled": false,
"editor.suggestOnTriggerCharacters": false,
"editor.acceptSuggestionOnCommitCharacter": false,
"editor.wordBasedSuggestions": "off",
"editor.quickSuggestions": {
    "other": "off",
    "comments": "off",
    "strings": "off"
}
```

**To reverse:** Remove these settings or set to:
```json
"editor.suggest.enabled": true,
"editor.parameterHints.enabled": true,
"editor.suggestOnTriggerCharacters": true,
"editor.acceptSuggestionOnCommitCharacter": true,
"editor.wordBasedSuggestions": "matchingDocuments",
"editor.quickSuggestions": {
    "other": "on",
    "comments": "off",
    "strings": "off"
}
```

---

### 2. Python-Specific Settings

Added to the `[python]` section:

```json
"[python]": {
    "editor.formatOnType": true,
    "editor.defaultFormatter": "ms-python.autopep8",
    "editor.formatOnSave": true,
    "editor.suggest.enabled": false,
    "editor.quickSuggestions": {
        "other": "off",
        "comments": "off",
        "strings": "off"
    }
}
```

**To reverse:** Remove the last two entries from `[python]` section:
```json
"[python]": {
    "editor.formatOnType": true,
    "editor.defaultFormatter": "ms-python.autopep8",
    "editor.formatOnSave": true
}
```

---

### 3. Python Language Server Settings

```json
"python.analysis.completeFunctionParens": false,
"python.languageServer": "None"
```

**To reverse:** Remove these or set to:
```json
"python.analysis.completeFunctionParens": true,
"python.languageServer": "Pylance"
```

---

### 4. Cursor AI Completions

```json
"cursor.completions.enabled": false
```

**To reverse:** Set to:
```json
"cursor.completions.enabled": true
```

---

### 5. GitHub Copilot

```json
"github.copilot.editor.enableAutoCompletions": false
```

**To reverse:** Set to:
```json
"github.copilot.editor.enableAutoCompletions": true
```

---

### 6. Codeium

```json
"codeium.enabled": false
```

**To reverse:** Remove this setting or set to:
```json
"codeium.enabled": true
```

---

## Settings Already Disabled (Not Changed)

These were already set to false before our changes:
```json
"editor.inlineSuggest.enabled": false
```

---

## Quick Restore: Full Settings Block

To quickly restore autocomplete functionality, add/change these settings:

```json
{
    "editor.suggest.enabled": true,
    "editor.parameterHints.enabled": true,
    "editor.suggestOnTriggerCharacters": true,
    "editor.acceptSuggestionOnCommitCharacter": true,
    "editor.wordBasedSuggestions": "matchingDocuments",
    "editor.quickSuggestions": {
        "other": "on",
        "comments": "off",
        "strings": "off"
    },
    "cursor.completions.enabled": true,
    "github.copilot.editor.enableAutoCompletions": true,
    "python.languageServer": "Pylance",
    "python.analysis.completeFunctionParens": true
}
```

And remove the autocomplete-related settings from the `[python]` section.

---

## Notes

- After making any settings changes, reload the window: `Cmd+Shift+P` → "Developer: Reload Window"
- Settings file location (macOS): `~/Library/Application Support/Cursor/User/settings.json`
- You can also access settings via: `Cmd+,` or `File > Preferences > Settings`
