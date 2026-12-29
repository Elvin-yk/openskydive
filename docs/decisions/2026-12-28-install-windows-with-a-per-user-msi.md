# Install Windows with a per-user MSI

- **Date:** 2026-12-28
- **Status:** Accepted. The [0.1.4 release run](https://github.com/wr-web/openskydive/actions/runs/52427101462) built the MSI, installed it on a hosted Windows runner, ran its CLI and daemon, and removed it. The 0.1.0 ZIP then opened with the same profile. Opening the installed client on a personal PC and replacing one MSI with another still need a check.
- **Supersedes:** The Windows ZIP download in [D083](../DECISIONS.md#d083--2026-12-22--gate-github-releases-on-tested-python-and-windows-packages) and the ZIP candidate in [D124](../DECISIONS.md#d124--2026-12-23--check-windows-portable-rollback-with-the-shipped-baseline)

## Context and evidence

Releases up to 0.1.3 carried a portable ZIP of about 204 MB. People had to extract the complete archive, find `OpenSkydive.exe` among the Electron files, and delete the old folder on every update. Windows showed no Start menu entry and no way to uninstall.

## Decision and trade-offs

- **Publish `OpenSkydive-<version>-windows-x64.msi` in place of the ZIP.** The release still has the same number of files, and a missing or changed MSI stops it.
- **Install for the current user** in `%LOCALAPPDATA%\Programs\OpenSkydive`, without administrator rights. The Start menu gets **OpenSkydive** and **OpenSkydive Demo**, which replaces `Start Demo.cmd`. The installer shows only a progress window.
- **Let any version replace any other.** An MSI version has no prerelease part, so a release candidate and its final version compare as equal. Running an earlier MSI rolls back. `REINSTALLMODE=amus` prevents Windows from dropping a bundled DLL that is older than the installed one.
- **Leave the program folder unchanged at run time.** The package contains the Python bytecode, as the macOS app does. `comtypes` still writes its interface modules on first use, and the uninstaller removes them.
- **Build with WiX 5.0.2**, installed by version from NuGet into the temporary build folder. It is under MS-RL. WiX 6 and 7 require accepting the Open Source Maintenance Fee agreement.
- **Verify before staging.** The builder unpacks the MSI without registering it, compares every file with the bundle, and runs the existing CLI, daemon and renderer checks on that copy. CI then installs it, runs it, uninstalls it, and reopens the 0.1.0 ZIP with the same profile.

**Accepted costs:** The MSI is unsigned, so SmartScreen still warns about an unknown publisher. There is no portable Windows download. WiX 5 receives no further fixes. [Harvested files in a per-user package](https://docs.firegiant.com/wix/schema/wxs/files/) do not pass Microsoft's optional ICE validation, so the build does not run it. Replacing one MSI with another is untested until a second MSI exists.

**Alternatives rejected:**

- *Publish the ZIP as well:* two Windows downloads to explain and test for the same files.
- *Install for all users:* it needs administrator approval for an unsigned package.
- *NSIS or `electron-builder`:* they produce an EXE installer or replace the existing builder and its pinned inputs.

## Migration and rollback

The profile in `~/.openskydive` and the client preferences stay where they are, so a ZIP user keeps all settings. Quit the old copy, install the MSI, then delete the extracted folder. Uninstalling keeps the profile.

To return to the ZIP, revert the installer definition, `scripts/release.py`, `scripts/check_install.py`, both workflows and their tests together. Never change the `UpgradeCode` in `scripts/windows-installer.wxs`, since Windows would then install a second copy.
