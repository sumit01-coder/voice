import fs from 'node:fs';
import path from 'node:path';

export interface FirebaseClientConfig {
  projectId: string;
  appId: string;
  apiKey: string;
  authDomain: string;
  firestoreDatabaseId: string;
  storageBucket: string;
  messagingSenderId: string;
  measurementId: string;
  oAuthClientId: string;
  recaptchaSiteKey: string;
}

/**
 * Loads key=value pairs from a local .env file into targetEnv without overwriting
 * variables already provided by the host environment.
 */
export function loadLocalEnvFile(
  envFilePath: string = path.resolve(process.cwd(), '.env'),
  targetEnv: Record<string, string | undefined> = process.env,
): number {
  if (!fs.existsSync(envFilePath)) return 0;
  let loaded = 0;
  try {
    const raw = fs.readFileSync(envFilePath, 'utf8');
    for (const rawLine of raw.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith('#')) continue;
      const eqIdx = line.indexOf('=');
      if (eqIdx <= 0) continue;

      const key = line.slice(0, eqIdx).trim();
      if (!/^[A-Z0-9_]+$/i.test(key)) continue;

      let value = line.slice(eqIdx + 1).trim();
      if (
        (value.startsWith('"') && value.endsWith('"') && value.length >= 2) ||
        (value.startsWith("'") && value.endsWith("'") && value.length >= 2)
      ) {
        value = value.slice(1, -1);
      }

      if (targetEnv[key] === undefined || targetEnv[key] === '') {
        targetEnv[key] = value;
        loaded += 1;
      }
    }
  } catch {
    return 0;
  }
  return loaded;
}

/**
 * Resolves public Firebase web client configuration strictly from environment variables first,
 * with an optional untracked local firebase-applet-config.json fallback for managed previews.
 */
export function resolveFirebaseClientConfig(
  env: Record<string, string | undefined> = process.env,
  fallbackConfigPath: string | null = path.resolve(process.cwd(), 'firebase-applet-config.json'),
): FirebaseClientConfig | null {
  let fileCfg: Partial<FirebaseClientConfig> = {};
  if (fallbackConfigPath && fs.existsSync(fallbackConfigPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(fallbackConfigPath, 'utf8')) as Partial<FirebaseClientConfig>;
      if (parsed && typeof parsed === 'object') {
        fileCfg = parsed;
      }
    } catch {
      fileCfg = {};
    }
  }

  const pick = (envKey: string, fallbackVal?: string): string => {
    const fromEnv = env[envKey]?.trim();
    if (fromEnv) return fromEnv;
    return (fallbackVal || '').trim();
  };

  const cfg: FirebaseClientConfig = {
    projectId: pick('FIREBASE_PROJECT_ID', fileCfg.projectId),
    appId: pick('FIREBASE_APP_ID', fileCfg.appId),
    apiKey: pick('FIREBASE_API_KEY', fileCfg.apiKey),
    authDomain: pick('FIREBASE_AUTH_DOMAIN', fileCfg.authDomain),
    firestoreDatabaseId: pick('FIREBASE_DATABASE_ID', fileCfg.firestoreDatabaseId),
    storageBucket: pick('FIREBASE_STORAGE_BUCKET', fileCfg.storageBucket),
    messagingSenderId: pick('FIREBASE_MESSAGING_SENDER_ID', fileCfg.messagingSenderId),
    measurementId: pick('FIREBASE_MEASUREMENT_ID', fileCfg.measurementId),
    oAuthClientId: pick('FIREBASE_OAUTH_CLIENT_ID', fileCfg.oAuthClientId),
    recaptchaSiteKey: pick('FIREBASE_RECAPTCHA_SITE_KEY', fileCfg.recaptchaSiteKey),
  };

  if (!cfg.apiKey || !cfg.projectId || !cfg.firestoreDatabaseId) {
    return null;
  }
  return cfg;
}
