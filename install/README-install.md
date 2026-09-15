# Installing FlyBrain

No programming needed. The installer checks your computer, tells you honestly how well FlyBrain will run on it,
then downloads everything it needs by itself, including Python (via [uv](https://docs.astral.sh/uv/), a small tool
from Astral that installs into your user folder).

**You need:** a 64-bit Windows 10/11 PC, a Mac with Apple Silicon (M1 or newer) on macOS 12+ (14+ recommended),
or a 64-bit Linux PC. At least **8 GB of memory** (16 GB is more comfortable) and an internet connection.

| your computer | free disk needed | downloaded |
|---|---|---|
| Mac (Apple Silicon), or any computer without a supported graphics card | ~8 GB | ~1.5 GB |
| NVIDIA graphics card (Windows or Linux) | ~12 GB | ~4-5 GB |
| AMD Radeon graphics card (Linux only) | ~25 GB | ~8 GB |

The whole installation takes 5-40 minutes, mostly downloading.

## Windows

1. On the GitHub page, click the green **Code** button, then **Download ZIP**.
2. Open your Downloads folder, right-click the ZIP file, choose **Extract All...** and click **Extract**.
   (Do not run anything from inside the ZIP without extracting it first.)
3. In the extracted folder, double-click **Install FlyBrain (Windows).bat**. If a blue box says
   "Windows protected your PC", click **More info**, then **Run anyway**. Read the report, answer the questions,
   and wait until the window says **Done.**

To start FlyBrain afterwards: double-click **Start FlyBrain.bat** in the same folder (or the FlyBrain icon on your
Desktop). Your browser opens http://localhost:8765. Keep the black window open while you use FlyBrain; close it to stop.

## macOS

1. On the GitHub page, click the green **Code** button, then **Download ZIP**. (Safari unzips it for you; otherwise
   double-click the ZIP in Downloads.)
2. In the folder, **Control-click** (or right-click) **Install FlyBrain (macOS).command**, choose **Open**, then
   **Open** again. This is needed once because the file is not signed by Apple (Gatekeeper).
   On **macOS 15 or newer** that is not offered: double-click the file, click **Done**, open
   **System Settings > Privacy & Security**, scroll down and click **Open Anyway** next to the file's name.
   If Terminal asks for access to your Downloads folder, click **Allow**.
3. Read the report, answer the questions, and wait until the Terminal window says **Done.**

To start FlyBrain afterwards: double-click **Start FlyBrain.command** in the same folder.

## Linux

1. On the GitHub page, click the green **Code** button, then **Download ZIP**, and extract it (right-click >
   **Extract Here**).
2. Right-click **install-flybrain-linux.sh** and choose **Run as a Program**. If your file manager has no such option,
   right-click inside the folder > **Open in Terminal** and type `bash install-flybrain-linux.sh` then Enter.
3. Read the report, answer the questions (it offers a FlyBrain icon for your Desktop and applications menu), and wait
   until it says **Done.**

To start FlyBrain afterwards: use the FlyBrain icon, or run `./start-flybrain.sh` in the folder.

AMD graphics cards also need your user in the `render` and `video` groups:
`sudo usermod -aG render,video $USER`, then log out and back in.

## What the verdicts mean

- **GREAT** - a graphics card FlyBrain can use was found (NVIDIA on Windows/Linux, Apple Silicon, AMD Radeon
  RX 6800 or newer on Linux). The installer just goes ahead.
- **WILL RUN SLOWLY** - no usable graphics card, so FlyBrain runs on the processor. It works, but slower than real
  time; the installer tells you roughly how much slower (a 10-core Apple M5 manages about 0.3x, a typical laptop much
  less). It asks **Install anyway? [y/N]** first.
- **MIGHT NOT RUN** - something is likely to stop it: an Intel Mac (PyTorch no longer supports them), a 32-bit system,
  Windows on ARM (runs by emulation, untested), macOS older than 12, less than 8 GB of memory, or too little disk
  space. It lists the reasons and asks **Install anyway? [y/N]**. You are free to try.

## Options (for people comfortable with a terminal)

Add them after the installer's name, e.g. `"./Install FlyBrain (macOS).command" --dry-run` or, in a Windows
Command Prompt in the folder, `"Install FlyBrain (Windows).bat" --cpu`.

- `--dry-run` - show the hardware report and what would be installed; change nothing.
- `--cpu` - use the processor even if there is a usable graphics card.
- `--yes` - answer yes to every question (unattended install).
- `--data-dir PATH` - use MaleCNS data files you already have (or download them there) instead of `data/`.

## Updating or repairing

Run the installer again. It keeps what is already fine, re-downloads missing or damaged data (an interrupted download
continues where it stopped), and swaps in a different PyTorch build if needed (after a new graphics driver, say). To
rebuild the brain cache, delete the `cache` folder first. For a new FlyBrain version, download and extract the new ZIP
and run its installer; `--data-dir` pointing at the old folder's `data` saves the 1.1 GB download.

## Uninstalling

Delete the FlyBrain folder: the Python environment (`.venv`), data, cache and launchers all live inside it. Also delete
the FlyBrain Desktop icon if you made one (on Linux also `~/.local/share/applications/flybrain.desktop`).

uv itself and its downloads stay in your user folder, as other programs may use them. To remove them too, run
`uv cache clean`, delete the folder that `uv python dir` prints, then delete `uv` and `uvx` from `~/.local/bin`
(Windows: `uv.exe`, `uvx.exe`, `uvw.exe` in `%USERPROFILE%\.local\bin`).

## Troubleshooting

Every run writes a log to `install/install.log`. Include it when you ask for help.

- **Mac: "cannot be opened because it is from an unidentified developer"** or **"Apple could not verify..."** -
  Gatekeeper; see macOS step 2. **"You do not have appropriate access privileges"** means the unzip tool dropped the
  file's "executable" permission: open Terminal, type `bash ` (with a space), drag the installer into the window,
  press Return.
- **Windows: "Windows protected your PC" (SmartScreen)** - click **More info** > **Run anyway**. To avoid it: before
  extracting, right-click the ZIP > **Properties** > tick **Unblock** > **OK**.
- **Antivirus deletes or blocks the .bat file** - some antivirus programs distrust any script that downloads a program
  (here: uv's official installer, via PowerShell). The .bat is plain text; open it in Notepad to read what it does.
  Allow it, or install uv yourself from https://docs.astral.sh/uv/ and run the .bat again.
- **"NVIDIA driver ... is too old"** or **"the graphics card was expected, but PyTorch cannot use it"** - update the
  driver: Windows from https://www.nvidia.com/drivers (or the NVIDIA app); Ubuntu `sudo ubuntu-drivers install`.
  Driver 580 or newer gets the newest PyTorch; the minimum is 528 (Windows) / 525 (Linux). Restart, then run the
  installer again: it replaces PyTorch with the matching build.
- **Company network or proxy** - set the proxy before starting the installer, from a terminal in the FlyBrain folder:
  Windows `set HTTPS_PROXY=http://proxy.example.com:8080` then `"Install FlyBrain (Windows).bat"`; macOS/Linux
  `export HTTPS_PROXY=http://proxy.example.com:8080` then the installer. If the proxy inspects encrypted traffic, also
  set `UV_NATIVE_TLS=1` and `SSL_CERT_FILE` to your company's certificate file. uv downloads Python from GitHub, so
  github.com has to be reachable.
- **Building the brain cache fails** - usually not enough free memory: close other programs and run the installer again.
- **Nothing happens at http://localhost:8765 / "address already in use"** - FlyBrain is probably already running in
  another window; close it and start again.
