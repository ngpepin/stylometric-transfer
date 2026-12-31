# -*- mode: python ; coding: utf-8 -*-

# Read-only defaults, relative to this file. Never add a *.private.json file: it can hold keys.
DATA = [
    (name, ".")
    for name in (
        "LICENSE.md",
        "prompts.json",
        "general-guidelines.md",
        "emoji-substitutions.json",
        "config.llm.json",
        "config.llm.roster.json",
        "config.tunables.json",
        "config.avoid.txt",
        "config.common_words.txt",
        "config.entity_blacklist.txt",
        "config.local_spelling_rules.json",
        "config.style_metrics.json",
        "config.style_reference.json",
        "config.rewrite_checks.json",
    )
]

a = Analysis(
    ['apply_fingerprint.py'],
    pathex=[],
    binaries=[],
    datas=DATA,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='apply_fingerprint',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
