import { ESLint } from "eslint";
import globals from "globals";
import { fileURLToPath } from "node:url";
const cwd = fileURLToPath(new URL("../../", import.meta.url));
const eslint = new ESLint({ cwd, overrideConfigFile: true, overrideConfig: [{
  files: ["src/wattcast/web/*.js"],
  languageOptions: {globals: globals.browser},
  rules: {"no-undef":"error","no-unused-vars":["error",{caughtErrors:"none"}],
    "no-eval":"error","no-implied-eval":"error","no-unreachable":"error","no-dupe-keys":"error"}
}] });
const results = await eslint.lintFiles(["src/wattcast/web/*.js"]);
console.log((await eslint.loadFormatter("stylish")).format(results));
if (results.some(r => r.errorCount || r.warningCount)) process.exitCode = 1;
