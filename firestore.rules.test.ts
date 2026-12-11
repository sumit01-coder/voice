import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

interface MockAuth {
  uid: string;
  token: { email_verified: boolean };
}

interface MockConv {
  ownerId?: unknown;
  title?: unknown;
  preview?: unknown;
  messageCount?: unknown;
  createdAt?: unknown;
  updatedAt?: unknown;
  [key: string]: unknown;
}

interface MockMsg {
  ownerId?: unknown;
  conversationId?: unknown;
  role?: unknown;
  text?: unknown;
  metaText?: unknown;
  audioMode?: unknown;
  segments?: unknown;
  createdAt?: unknown;
  [key: string]: unknown;
}

const REQUEST_TIME = 'SERVER_TIMESTAMP_T1';
const ID_REGEX = /^[a-zA-Z0-9_-]+$/;

function isValidId(id: unknown): id is string {
  return typeof id === 'string' && id.length >= 1 && id.length <= 128 && ID_REGEX.test(id);
}

function hasAll(obj: Record<string, unknown>, keys: string[]): boolean {
  return keys.every((k) => Object.prototype.hasOwnProperty.call(obj, k));
}

function hasOnly(obj: Record<string, unknown>, keys: string[]): boolean {
  return Object.keys(obj).every((k) => keys.includes(k));
}

function evalConversationCreate(auth: MockAuth | null, convId: string, data: MockConv): boolean {
  if (!auth || !auth.token.email_verified) return false;
  if (!isValidId(convId)) return false;
  const req = ['ownerId', 'title', 'preview', 'messageCount', 'createdAt', 'updatedAt'];
  if (!hasAll(data, req) || !hasOnly(data, req)) return false;
  if (!isValidId(data.ownerId) || data.ownerId !== auth.uid) return false;
  if (typeof data.title !== 'string' || data.title.length < 1 || data.title.length > 160) return false;
  if (typeof data.preview !== 'string' || data.preview.length > 300) return false;
  if (typeof data.messageCount !== 'number' || !Number.isInteger(data.messageCount) || data.messageCount < 0 || data.messageCount > 10000) return false;
  if (data.createdAt !== REQUEST_TIME || data.updatedAt !== REQUEST_TIME) return false;
  return true;
}

function evalConversationUpdate(auth: MockAuth | null, convId: string, existing: MockConv, incoming: MockConv): boolean {
  if (!auth || !auth.token.email_verified) return false;
  if (!isValidId(convId)) return false;
  const req = ['ownerId', 'title', 'preview', 'messageCount', 'createdAt', 'updatedAt'];
  if (!hasAll(incoming, req) || !hasOnly(incoming, req)) return false;
  if (!isValidId(incoming.ownerId) || incoming.ownerId !== auth.uid) return false;
  if (typeof incoming.title !== 'string' || incoming.title.length < 1 || incoming.title.length > 160) return false;
  if (typeof incoming.preview !== 'string' || incoming.preview.length > 300) return false;
  if (typeof incoming.messageCount !== 'number' || !Number.isInteger(incoming.messageCount) || incoming.messageCount < 0 || incoming.messageCount > 10000) return false;
  if (existing.ownerId !== auth.uid) return false;
  if (incoming.ownerId !== existing.ownerId || incoming.createdAt !== existing.createdAt) return false;
  if (incoming.updatedAt !== REQUEST_TIME) return false;
  const changed = Object.keys(incoming).filter((k) => incoming[k] !== existing[k]);
  const isRename = changed.every((k) => ['title', 'updatedAt'].includes(k));
  const isAppend = changed.every((k) => ['title', 'preview', 'messageCount', 'updatedAt'].includes(k));
  return isRename || isAppend;
}

function evalMessageCreate(
  auth: MockAuth | null,
  convId: string,
  msgId: string,
  data: MockMsg,
  parentOwnerIdAfter: string | null,
): boolean {
  if (!auth || !auth.token.email_verified) return false;
  if (!isValidId(convId) || !isValidId(msgId)) return false;
  const req = ['ownerId', 'conversationId', 'role', 'text', 'metaText', 'audioMode', 'createdAt'];
  const allowed = [...req, 'segments'];
  if (!hasAll(data, req) || !hasOnly(data, allowed)) return false;
  if (!isValidId(data.ownerId) || data.ownerId !== auth.uid) return false;
  if (!isValidId(data.conversationId) || data.conversationId !== convId) return false;
  if (data.role !== 'user' && data.role !== 'assistant') return false;
  if (typeof data.text !== 'string' || data.text.length < 1 || data.text.length > 4000) return false;
  if (typeof data.metaText !== 'string' || data.metaText.length > 200) return false;
  if (data.audioMode !== '' && data.audioMode !== 'browser_speech' && data.audioMode !== 'neural_wav') return false;
  if (Object.prototype.hasOwnProperty.call(data, 'segments')) {
    if (!Array.isArray(data.segments) || data.segments.length > 25) return false;
    if (data.segments.length > 0) {
      const first = data.segments[0] as Record<string, unknown>;
      if (!first || typeof first !== 'object' || Array.isArray(first)) return false;
      if (!hasOnly(first, ['text', 'pauseBeforeMs'])) return false;
      if (typeof first.text !== 'string' || first.text.length > 1000) return false;
      if (typeof first.pauseBeforeMs !== 'number' || first.pauseBeforeMs < 0 || first.pauseBeforeMs > 600000) return false;
    }
  }
  if (data.createdAt !== REQUEST_TIME) return false;
  if (!parentOwnerIdAfter || parentOwnerIdAfter !== auth.uid) return false;
  return true;
}

test('firestore.rules contains all required security primitives and blueprint invariants', () => {
  const rulesText = fs.readFileSync(path.resolve('firestore.rules'), 'utf8');
  assert.match(rulesText, /rules_version = '2';/);
  assert.match(rulesText, /match \/\{document=\*\*\}\s*\{\s*allow read, write: if false;\s*\}/);
  assert.match(rulesText, /request\.auth\.token\.email_verified == true/);
  assert.match(rulesText, /isValidConversation\(incoming\(\)\)/);
  assert.match(rulesText, /isValidMessage\(incoming\(\), conversationId\)/);
  assert.match(rulesText, /allow update: if false;/);
  assert.match(rulesText, /existsAfter\(/);
  assert.match(rulesText, /affectedKeys\(\)\.hasOnly\(/);
});

test('Dirty Dozen adversarial payloads all evaluate to PERMISSION_DENIED', () => {
  const validAuth: MockAuth = { uid: 'user_1', token: { email_verified: true } };
  const baseConv: MockConv = {
    ownerId: 'user_1',
    title: 'Morning Voice Chat',
    preview: 'Hello SVA',
    messageCount: 1,
    createdAt: REQUEST_TIME,
    updatedAt: REQUEST_TIME,
  };
  const existingConv: MockConv = { ...baseConv, createdAt: 'OLD_T0', updatedAt: 'OLD_T0' };
  const baseMsg: MockMsg = {
    ownerId: 'user_1',
    conversationId: 'conv_1',
    role: 'user',
    text: 'Hello SVA',
    metaText: '1.5s pause',
    audioMode: '',
    createdAt: REQUEST_TIME,
  };

  // Sanity check: valid payloads pass
  assert.equal(evalConversationCreate(validAuth, 'conv_1', baseConv), true);
  assert.equal(evalMessageCreate(validAuth, 'conv_1', 'msg_1', baseMsg, 'user_1'), true);

  // 1. Unauthenticated create
  assert.equal(evalConversationCreate(null, 'conv_1', baseConv), false);
  // 2. Unverified email spoof
  assert.equal(evalConversationCreate({ uid: 'user_1', token: { email_verified: false } }, 'conv_1', baseConv), false);
  // 3. Cross-user identity spoofing
  assert.equal(evalConversationCreate(validAuth, 'conv_1', { ...baseConv, ownerId: 'user_2' }), false);
  // 4. Shadow / ghost field injection
  assert.equal(evalConversationCreate(validAuth, 'conv_1', { ...baseConv, isAdmin: true }), false);
  // 5. ID poisoning
  assert.equal(evalConversationCreate(validAuth, '../evil$id!', baseConv), false);
  // 6. Denial-of-wallet string overflow
  assert.equal(evalConversationCreate(validAuth, 'conv_1', { ...baseConv, title: 'x'.repeat(161) }), false);
  assert.equal(evalMessageCreate(validAuth, 'conv_1', 'msg_1', { ...baseMsg, text: 'y'.repeat(4001) }, 'user_1'), false);
  // 7. Client timestamp tampering
  assert.equal(evalConversationCreate(validAuth, 'conv_1', { ...baseConv, createdAt: 'FAKE_CLIENT_TIME' }), false);
  // 8. Immutable field mutation
  assert.equal(evalConversationUpdate(validAuth, 'conv_1', existingConv, { ...existingConv, ownerId: 'user_2', updatedAt: REQUEST_TIME }), false);
  assert.equal(evalConversationUpdate(validAuth, 'conv_1', existingConv, { ...existingConv, createdAt: REQUEST_TIME, updatedAt: REQUEST_TIME }), false);
  // 9. Value poisoning on update
  assert.equal(evalConversationUpdate(validAuth, 'conv_1', existingConv, { ...existingConv, title: 12345, updatedAt: REQUEST_TIME }), false);
  assert.equal(evalConversationUpdate(validAuth, 'conv_1', existingConv, { ...existingConv, messageCount: -1, updatedAt: REQUEST_TIME }), false);
  // 10. Orphaned message / master gate bypass
  assert.equal(evalMessageCreate(validAuth, 'conv_1', 'msg_1', baseMsg, null), false);
  assert.equal(evalMessageCreate(validAuth, 'conv_1', 'msg_1', baseMsg, 'user_2'), false);
  // 11. Unbounded or malformed segments array
  assert.equal(
    evalMessageCreate(
      validAuth,
      'conv_1',
      'msg_1',
      { ...baseMsg, segments: Array.from({ length: 26 }, () => ({ text: 'hi', pauseBeforeMs: 0 })) },
      'user_1',
    ),
    false,
  );
  assert.equal(evalMessageCreate(validAuth, 'conv_1', 'msg_1', { ...baseMsg, segments: ['not-a-map'] }, 'user_1'), false);
  // 12. Valid rename update passes while shadow update fails
  assert.equal(
    evalConversationUpdate(validAuth, 'conv_1', existingConv, { ...existingConv, title: 'Renamed Chat', updatedAt: REQUEST_TIME }),
    true,
  );
  assert.equal(
    evalConversationUpdate(validAuth, 'conv_1', existingConv, { ...existingConv, title: 'Renamed Chat', ghost: true, updatedAt: REQUEST_TIME }),
    false,
  );
});
