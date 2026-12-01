// Packs a self-contained DSH bundle directory: plugin + Dreaming CLI with core and providers vendored next to
// them and package imports rewritten to relative paths, so the directory works without npm install (DSH
// provides the @deepseek-ai/* peers). Link or copy it into a profile's node_modules.
// Usage: node scripts/pack-dsh-bundle.mjs <outDir> [--patch=<cordis.patch.yml>] [--name=<package name>]
import { cpSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const root = resolve(import.meta.dirname, '..')
const out = process.argv[2]
if (!out) { console.error('usage: pack-dsh-bundle.mjs <outDir> [--patch=file] [--name=pkg]'); process.exit(2) }
const opt = (k) => process.argv.find((a) => a.startsWith(`--${k}=`))?.slice(k.length + 3)
const pkgs = join(root, 'packages')
rmSync(out, { recursive: true, force: true })
mkdirSync(out, { recursive: true })

const rewrite = (code, toCore, toProviders) =>
  code.replaceAll('from "@pa-mem/core"', `from "${toCore}"`).replaceAll('from "@pa-mem/providers"', `from "${toProviders}"`)
const copyDir = (from, to, toCore, toProviders) => {
  mkdirSync(to, { recursive: true })
  for (const f of readdirSync(from).filter((f) => f.endsWith('.ts'))) {
    writeFileSync(join(to, f), rewrite(readFileSync(join(from, f), 'utf8'), toCore, toProviders))
  }
}
copyDir(join(pkgs, 'core/src'), join(out, 'core'), './index.ts', '../providers/index.ts')
copyDir(join(pkgs, 'providers/src'), join(out, 'providers'), '../core/index.ts', './index.ts')
for (const f of ['plugin.ts', 'prestep.ts', 'daylog.ts', 'daylog-entries.ts']) {
  writeFileSync(join(out, f), rewrite(readFileSync(join(pkgs, 'dsh/src', f), 'utf8'), './core/index.ts', './providers/index.ts'))
}
writeFileSync(join(out, 'dream.ts'), rewrite(readFileSync(join(pkgs, 'dsh/bin/dream.ts'), 'utf8'), './core/index.ts', './providers/index.ts')
  .replaceAll('from "../src/daylog', 'from "./daylog'))
const patch = opt('patch') ? readFileSync(resolve(opt('patch')), 'utf8') : readFileSync(join(pkgs, 'dsh/cordis.patch.yml'), 'utf8').replace("'./src/plugin.ts'", "'./plugin.ts'")
writeFileSync(join(out, 'cordis.patch.yml'), patch)
const dshPkg = JSON.parse(readFileSync(join(pkgs, 'dsh/package.json'), 'utf8'))
writeFileSync(join(out, 'package.json'), JSON.stringify({
  name: opt('name') ?? 'pa-memory-dsh-bundle',
  version: dshPkg.version,
  private: true,
  type: 'module',
  main: 'plugin.ts',
  exports: { '.': './plugin.ts' },
  engines: { dsh: dshPkg.engines.dsh },
  dsh: { bundle: { patch: './cordis.patch.yml' } },
  peerDependencies: dshPkg.peerDependencies,
}, null, 2) + '\n')
cpSync(join(root, 'LICENSE'), join(out, 'LICENSE'))
console.log(`packed DSH bundle -> ${out}`)
