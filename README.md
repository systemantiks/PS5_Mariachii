<h1 align="center">
  <img src="docs/artwork/mariachii.webp" width="100%" alt="Mariachii">
</h1>

<p align="center">
  <a href="#getting-started"><img src="docs/artwork/badges/platform.svg" alt="Platform — PS5 and PS5 Pro"></a>
  <a href="docs/gpu-architecture.md"><img src="docs/artwork/badges/graphics.svg" alt="Graphics — Vulkan 1.3"></a>
  <a href="docs/kernel-and-threading.md"><img src="docs/artwork/badges/emulation.svg" alt="High-level emulation (HLE)"></a>
  <a href="LICENSE"><img src="docs/artwork/badges/license.svg" alt="License — GNU GPL v3"></a>
</p>

<p align="center">
  <strong>Open-source Switch 2 emulation for PlayStation 5 and PS5&nbsp;Pro</strong><br>
  Created by <a href="https://github.com/mihawk-99">mihawk-99</a> &nbsp;·&nbsp; <a href="https://x.com/Mihawk9_9">@Mihawk9_9 on X</a>
</p>

<p align="center">
  <a href="docs/releases/alpha-1.3.md">Alpha 1.3 notes</a> &nbsp;·&nbsp;
  <a href="README.fr.md" lang="fr">Français</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#compatibility">Compatibility</a> &nbsp;·&nbsp;
  <a href="#getting-started">Getting started</a> &nbsp;·&nbsp;
  <a href="#library-and-controls">Library and controls</a> &nbsp;·&nbsp;
  <a href="#contributing">Contributing</a> &nbsp;·&nbsp;
  <a href="#license-and-third-party-terms">License</a>
</p>

<p align="center">
  <img src="docs/artwork/important-warning.svg" width="100%" alt="Important warning about piracy and permitted software">
</p>

## Mariachii is an independent homebrew project, not a piracy project.

- **Piracy is not condoned.**
- **Use only software you’re authorized to run and copy.** This includes any updates, add-ons and local copies needed during play. An unencrypted file alone tells you nothing about those permissions.
- **No commercial games or guest system files are bundled.** Mariachii uses high-level emulation (HLE) to provide the system services that software calls. You don’t need a guest console firmware dump, guest BIOS or game decryption keys.
- **No game decryption.** Mariachii does not import game decryption keys, decrypt encrypted game packages or provide tools to bypass their copy protection.
- **Keep unauthorized copies and links out of this project.** Don’t request or share proprietary games, firmware, keys or instructions for bypassing access controls anywhere in this project.

---

Mariachii is an independent NX2 emulator for **PS5 and PS5 Pro**. It runs supported, unencrypted Switch 2 software directly on the console, with DualSense controls, audio and per-game saves. Once installed, you can play offline.

**We built PS5_Mariachii from the ground up for PS5.** It features its own ARM64→x64 CPU translator, microkernel, Direct Memory manager, parallel Vulkan renderer, clean-room SM86/Maxwell shader compiler (`shader/native`), GPU compute ASTC/BC3 codecs, ZBIC decompressor, and Host1x video bridge. See the [component credits and GPL-3.0 §7(b)/(c) terms](NOTICE.md).

## Architecture

Mariachii translates the game’s ARM64 instructions for the PS5 processor. Its graphics engine groups drawing commands into batches that four workers can prepare in parallel. The engine preserves the order the game expects and can start reading the next frame’s commands while the workers finish the current one.

<a href="docs/artwork/architecture.svg">
  <img src="docs/artwork/architecture.svg" width="100%" alt="Mariachii architecture. The loader starts the game. The CPU and kernel run it using guest memory. The renderer decodes graphics commands, records work in parallel and submits the frame to the PS5 for display.">
</a>

<p align="center">
  <a href="docs/artwork/architecture.svg">Full-size diagram</a> &nbsp;·&nbsp;
  <a href="docs/architecture.md">Architecture guide</a> &nbsp;·&nbsp;
  <a href="docs/gpu-architecture.md">Graphics pipeline</a>
</p>

## Compatibility

**Mariachii is experimental.** Most testing has been on PS5 Pro. Some programs run well, while others have rendering errors, freeze during area changes or fail to start. Performance varies by software, scene and console model.

Sustained 60 FPS remains a goal. Current priorities include loading textures on time, reducing stutter during area changes and preventing memory exhaustion in long sessions.

## Getting started

You’ll need a PS5 or PS5 Pro already configured to run homebrew. Check the terms that apply to your console and software. Mariachii does not configure system software or provide platform authorization.

**The first time each player opens Home**, press **Cross** to continue with automatic downloads or **Circle** to use Home offline for everyone. Use **L1/R1** to read the notice in another language before any request. [What gets downloaded?](DOWNLOADS.md)

1. **Install Mariachii.** Extract `PPSA99021.zip` and copy the entire `PPSA99021` folder to `/data/homebrew/` on your console. To build the same version yourself, use the accompanying `Mariachii-Source.tar.gz` and [source build guide](docs/releasing.md).
2. **Add your software.** Place `.nro` homebrew applications or supported unencrypted `.nup` packages in `/data/mariachii/roms/` on the console or in `mariachii/roms/` at the root of a USB drive. Packages can combine base files, updates and additional content automatically. Mariachii cannot verify purchases or grant access rights.
3. **Launch a title.** Open Mariachii from your homebrew launcher. If the library is empty, choose **Refresh library**. Select a title with **Cross**. Press **L1 + Touchpad** to open the Quick Menu. To return to the library, select **Quit to Launcher** and hold **Cross** to confirm.

**Saves** stay on the console, even when software runs from USB. The first player’s saves live in `/data/mariachii/save/`. Other players use `/data/mariachii/profiles/<number>/save/`. Back up each player’s saves before testing a new build.

## Library and controls

- **Mariachii GameDB.** The library reads each game’s internal information and uses its application ID to look up missing titles. Choose from 32 interface languages in **Settings → Interface Language**. Menus follow your choice, including right-to-left navigation in Arabic. Library titles use it when available.
- **Game language.** Each player can choose from 18 options under **Settings → System/Game Language**. The preference takes effect the next time a supported game starts. Games with their own language settings may override it.
- **DualSense & On-Screen Keyboard.** Inspect the controller in 3D, test sticks and triggers, and remap buttons under **Settings → Controllers**. Remapping changes gameplay controls while menu navigation stays the same. Titles requesting text entry open the built-in **Jardin Keyboard** (`swkbd` HLE) over the live game backdrop.
- **Display & Overlay.** Adjust VSync under **Graphics & Display**. Choose between the **Jardín**, **Sol** and **Cristal** themes and scale from **80% to 130%** in **Settings → Performance Overlay**, showing frame rate, internal resolution, and live shader compilation in Full mode.

### Downloads and offline play

You can browse and play offline. **Settings → Graphics & Display → Offline mode** pauses name, artwork and event downloads for all players. The built-in catalog and previously saved content remain available. You can also create an empty `/data/mariachii/offline.mode` file before startup.

- **Download names & artwork** is on by default. Mariachii looks up missing names on Switchbrew and downloads metadata, logos and backgrounds from LaunchBox. You can turn this off for each player in **Settings → Graphics & Display**.
- **Download events** is on by default. Home checks GitHub Pages for updates. You can turn this off separately in the same menu.

These services can see your IP address and the files requested. Image requests can identify games you haven’t played. Home matches catalogs locally and does not upload your saves, library file or paths. **Clear artwork cache** in the same menu removes downloaded names and artwork for all players. To keep the cache from refilling, turn on Offline mode first. See the [English and French guide](DOWNLOADS.md).

## Contributing

Bug reports belong in [GitHub Issues](https://github.com/mihawk-99/PS5_Mariachii/issues). Code and asset contributions go through [pull requests](https://github.com/mihawk-99/PS5_Mariachii/pulls).

**No human-written code accepted: PS5_Mariachii only accepts LLM-written pull requests (zero human-slop), and every PR must declare the AI model and reasoning effort used. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.**

Describe what changed and how you tested it. For performance improvements, include your console model and before-and-after measurements. Keep game files and private saves out of pull requests and issues. The [developer guide](docs/README.md) covers the architecture, test suite and performance measurements.

For code or artwork from another project, link the original version, explain what you changed and include its license and credits. Share only material you have permission to contribute and redistribute.

## License and third-party terms

Mariachii is free software under the [GNU General Public License, version 3](LICENSE) (`GPL-3.0-only`), with additional attribution terms under **Section 7(b) and 7(c)** documented in [NOTICE.md](NOTICE.md), provided without warranty to the extent permitted by law. You may modify and redistribute it under those terms. Individual files, third-party software and assets retain their [own notices and licenses](NOTICE.md).

> **Using This Code?**
> - **Legal requirements (`GPL-3.0-only` + §7(b)/(c)):** If you redistribute PS5_Mariachii or reuse its GPL-3.0 code in a derivative work, you must keep it under GPL-3.0, provide corresponding source code, preserve `Copyright © 2026 Mihawk (https://github.com/mihawk-99) — PS5_Mariachii` in source headers, `NOTICE.md`, and interactive Appropriate Legal Notices (**About / Licenses** and startup banner), and clearly mark modified versions as modified.
> - **Community credit (appreciated, not a separate legal restriction):** If PS5_Mariachii's architecture, benchmarks, or clean-room implementations help your own project, a visible link back to [`mihawk-99/PS5_Mariachii`](https://github.com/mihawk-99/PS5_Mariachii) in your `README.md` is greatly appreciated!

**Mariachii uses code from [FFmpeg](https://ffmpeg.org/) under the [GNU LGPL version 2.1 or later](LICENSES/LGPL-2.1.txt).** The matching `Mariachii-Source.tar.gz` goes alongside each public PS5 ZIP. It includes source and [instructions for rebuilding and relinking](docs/releasing.md), including with modified media libraries.

See the [component origins](docs/component-origins.md), [controller credits](ui/assets/Controllers.txt), [fonts and data providers](ui/assets/LICENSE-GameDB.txt) and [offline catalog](ui/assets/GameDB.txt). Downloading content gives you no additional rights to publish it. For attribution or rights concerns, [contact Mihawk](https://x.com/Mihawk9_9) with the file name, version and relevant details.

All trademarks belong to their respective owners. Mariachii is independent of Sony Interactive Entertainment and Nintendo. Neither company sponsors or endorses the project.

This product includes software developed by the University of California, Berkeley and its contributors. This product includes software developed by the NetBSD Foundation, Inc. and its contributors. This product includes software developed by Chris Provenzano. This product includes software developed by HD Associates, Inc and Jukka Antero Ukkonen.

<p align="center"><img src="docs/artwork/tram-line.svg" width="100%" alt=""></p>

<p align="center">
  <a href="ui/README.md#using-the-launcher">Controls</a> &nbsp;·&nbsp;
  <a href="https://github.com/mihawk-99">GitHub</a> &nbsp;·&nbsp;
  <a href="https://x.com/Mihawk9_9">X</a> &nbsp;·&nbsp;
  <a href="LICENSE">GNU GPL v3</a>
</p>
