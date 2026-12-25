//! Microsoft's C++ compiler, which `--compile_loop` needs on Windows: PyTorch
//! builds the CPU parts of a compiled loop with `cl`. pixi can't provide it
//! (conda-forge's Visual Studio packages only activate an existing install), so
//! it comes from Visual Studio Build Tools.

use crate::run_control::RunControl;
use crate::runner::{self, Exit, StreamOptions};
use crate::util::which;
use std::path::PathBuf;

#[cfg(any(windows, test))]
/// The variables `vcvars64.bat` sets that the compiler and linker read.
const WANTED: [&str; 12] = [
    "PATH",
    "INCLUDE",
    "LIB",
    "LIBPATH",
    "VCINSTALLDIR",
    "VCToolsInstallDir",
    "VSINSTALLDIR",
    "WindowsSdkDir",
    "WindowsSDKVersion",
    "UniversalCRTSdkDir",
    "UCRTVersion",
    "VSCMD_VER",
];

/// PyTorch only reads English compiler messages, hence the language pack.
const INSTALLER_OPTIONS: &str = "--passive --wait --norestart --addProductLang en-US \
     --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended";

#[cfg(any(windows, test))]
/// The wanted variables from the output of `set`.
fn parse_set(output: &str) -> Vec<(String, String)> {
    output
        .lines()
        .filter_map(|l| l.trim_end_matches('\r').split_once('='))
        .filter(|(k, _)| WANTED.iter().any(|w| w.eq_ignore_ascii_case(k)))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// The newest Visual Studio or Build Tools install that has the C++ compiler.
pub fn install_path() -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    let vswhere = ["ProgramFiles(x86)", "ProgramFiles"]
        .iter()
        .filter_map(|v| std::env::var_os(v))
        .map(|d| PathBuf::from(d).join(r"Microsoft Visual Studio\Installer\vswhere.exe"))
        .find(|p| p.is_file())?;
    let out = std::process::Command::new(vswhere)
        .args(["-latest", "-products", "*", "-utf8", "-property", "installationPath"])
        .args(["-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"])
        .output()
        .ok()?;
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!path.is_empty()).then(|| PathBuf::from(path))
}

/// The environment in which `cl` works, from `vcvars64.bat`.
#[cfg(windows)]
pub fn environment() -> Option<Vec<(String, String)>> {
    use std::os::windows::process::CommandExt;
    let script = install_path()?.join(r"VC\Auxiliary\Build\vcvars64.bat");
    if !script.is_file() {
        return None;
    }
    // /u: `set` writes UTF-16, so non-English folder names survive
    let out = std::process::Command::new("cmd")
        .raw_arg(format!("/u /d /s /c \"\"{}\" >nul && set\"", script.display()))
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let units: Vec<u16> = out.stdout.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let mut env = parse_set(&String::from_utf16_lossy(&units));
    env.push(("VSLANG".into(), "1033".into())); // English messages
    Some(env)
}

#[cfg(not(windows))]
pub fn environment() -> Option<Vec<(String, String)>> {
    None
}

/// Install Build Tools with the C++ workload through winget.
pub fn install(line: &mut dyn FnMut(&str), control: Option<&RunControl>) -> Result<(), String> {
    if !cfg!(windows) {
        return Err("This is only needed on Windows: on Linux, install gcc or clang from your distribution.".into());
    }
    if let Some(path) = install_path() {
        line(&format!("The C++ compiler is already installed in {}.\n", path.display()));
        return Ok(());
    }
    let winget = which("winget").ok_or(
        "winget wasn't found. Install \"Build Tools for Visual Studio\" from visualstudio.microsoft.com/downloads \
         and tick \"Desktop development with C++\".",
    )?;
    line(
        "Installing Visual Studio Build Tools with the C++ workload (several GB). Windows may ask for permission, \
         and Microsoft's installer shows its own progress window.\n",
    );
    let argv: Vec<String> = [
        &winget.to_string_lossy(),
        "install",
        "--id",
        "Microsoft.VisualStudio.2022.BuildTools",
        "--exact",
        "--source",
        "winget",
        "--accept-source-agreements",
        "--accept-package-agreements",
        "--override",
        INSTALLER_OPTIONS,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let options = StreamOptions { cwd: None, control, stop_file: None };
    let exit = runner::stream(&argv, &options, &mut *line);
    if exit == Exit::Cancelled {
        return Err("Stopped. If Microsoft's installer window is still open, close it there.".into());
    }
    match install_path() {
        Some(path) => {
            line(&format!("\n✅ C++ compiler installed in {}. Compile loop can use it now.\n", path.display()));
            Ok(())
        }
        None => Err("The C++ compiler still isn't there. If Windows asked to restart, do that and check again. If \
                     Build Tools were already installed, open \"Visual Studio Installer\", choose Modify and tick \
                     \"Desktop development with C++\"."
            .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_the_compiler_variables() {
        let env = parse_set("Path=C:\\vc\\bin;C:\\x\r\nINCLUDE=C:\\inc\r\nUSERNAME=someone\r\nnot a variable\r\n");
        assert_eq!(env, [("Path".into(), r"C:\vc\bin;C:\x".into()), ("INCLUDE".into(), r"C:\inc".into())]);
    }

    /// GitHub's Windows machines come with Visual Studio.
    #[cfg(windows)]
    #[test]
    fn finds_cl_on_a_machine_with_visual_studio() {
        if std::env::var_os("GITHUB_ACTIONS").is_none() {
            return;
        }
        let env = environment().expect("vcvars64.bat should run");
        let path = &env.iter().find(|(k, _)| k.eq_ignore_ascii_case("PATH")).expect("PATH").1;
        assert!(std::env::split_paths(path).any(|d| d.join("cl.exe").is_file()), "no cl.exe on {path}");
    }
}
