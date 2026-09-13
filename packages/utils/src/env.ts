import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const parseEnvValue = (rawValue: string): string => {
  const value = rawValue.trim();
  if (value.length >= 2 && ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'")))) {
    const quote = value[0];
    const inner = value.slice(1, -1);
    return quote === '"' ? inner.replace(/\\n/g, '\n').replace(/\\"/g, '"').replace(/\\\\/g, '\\') : inner;
  }
  const commentStart = value.search(/\s+#/);
  return commentStart >= 0 ? value.slice(0, commentStart).trimEnd() : value;
};

/** Loads the nearest project .env without overwriting environment variables supplied by the host. */
export const loadProjectEnvironment = (startDirectory = process.cwd()): string | undefined => {
  const candidates = [
    resolve(startDirectory, '.env'),
    resolve(startDirectory, '..', '.env'),
    resolve(startDirectory, '..', '..', '.env'),
    resolve(startDirectory, '..', '..', '..', '.env')
  ];
  const envPath = candidates.find((candidate) => existsSync(candidate));
  if (!envPath) return undefined;

  for (const line of readFileSync(envPath, 'utf8').split(/\r?\n/)) {
    if (!line.trim() || line.trimStart().startsWith('#')) continue;
    const match = line.match(/^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/);
    if (!match) continue;
    const [, key, rawValue] = match;
    if (process.env[key] === undefined) process.env[key] = parseEnvValue(rawValue);
  }
  return envPath;
};
