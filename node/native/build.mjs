import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const nodeRoot = path.resolve(here, "..");
const outFile = path.join(nodeRoot, "synbit_node.node");

function toolPath(name) {
  const cargoBin = path.join(os.homedir(), ".cargo", "bin");
  const candidate = path.join(cargoBin, process.platform === "win32" ? `${name}.exe` : name);
  return fs.existsSync(candidate) ? candidate : name;
}

export function buildNativeAddon() {
  const cargo = toolPath("cargo");
  const rustc = toolPath("rustc");
  const env = { ...process.env };
  const args = [];

  if (process.platform === "win32") {
    const sysroot = execFileSync(
      rustc,
      ["+stable-x86_64-pc-windows-gnu", "--print", "sysroot"],
      { encoding: "utf8" }
    ).trim();
    const tools = path.join(sysroot, "lib", "rustlib", "x86_64-pc-windows-gnu", "bin");
    env.PATH = `${path.join(tools, "self-contained")};${path.join(tools, "gcc-ld")};${env.PATH ?? ""}`;
    env.RUSTFLAGS = `${env.RUSTFLAGS ?? ""} -C linker=x86_64-w64-mingw32-gcc.exe -C link-self-contained=yes`;
    args.push("+stable-x86_64-pc-windows-gnu");
  }

  execFileSync(cargo, [...args, "build", "--release"], {
    cwd: here,
    env,
    stdio: "inherit",
  });

  const libName =
    process.platform === "win32"
      ? "synbit_node.dll"
      : process.platform === "darwin"
        ? "libsynbit_node.dylib"
        : "libsynbit_node.so";
  const built = path.join(here, "target", "release", libName);
  fs.copyFileSync(built, outFile);
  return outFile;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const built = buildNativeAddon();
  console.log(`Built ${built}`);
}
