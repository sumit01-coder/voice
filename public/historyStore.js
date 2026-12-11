/**
 * Pure conversation history store and blueprint-synchronized payload sanitizer.
 * Shared between browser UI (localStorage + Firestore sync) and Node unit tests.
 */

export const BLUEPRINT_LIMITS = Object.freeze({
  ID_MAX: 128,
  ID_PATTERN: /^[a-zA-Z0-9_-]+$/,
  TITLE_MAX: 160,
  PREVIEW_MAX: 300,
  MESSAGE_TEXT_MAX: 4000,
  META_TEXT_MAX: 200,
  SEGMENTS_MAX: 25,
  SEGMENT_TEXT_MAX: 1000,
  PAUSE_MAX_MS: 600000,
  MESSAGE_COUNT_MAX: 10000,
  ALLOWED_ROLES: Object.freeze(['user', 'assistant']),
  ALLOWED_AUDIO_MODES: Object.freeze(['', 'browser_speech', 'neural_wav']),
});

export function isValidEntityId(id) {
  return (
    typeof id === 'string' &&
    id.length >= 1 &&
    id.length <= BLUEPRINT_LIMITS.ID_MAX &&
    BLUEPRINT_LIMITS.ID_PATTERN.test(id)
  );
}

export function generateEntityId(prefix = 'conv') {
  const safePrefix = String(prefix).replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 16) || 'id';
  const rand = Math.random().toString(36).slice(2, 10);
  const ts = Date.now().toString(36);
  return `${safePrefix}_${ts}_${rand}`;
}

export function deriveConversationTitle(firstMessageText) {
  const clean = String(firstMessageText || '').replace(/\s+/g, ' ').trim();
  if (!clean) return 'Untitled Conversation';
  if (clean.length <= 56) return clean;
  return clean.slice(0, 53).trimEnd() + '...';
}

export function sanitizeSegments(segments) {
  if (!Array.isArray(segments) || segments.length === 0) return [];
  const out = [];
  for (let i = 0; i < Math.min(segments.length, BLUEPRINT_LIMITS.SEGMENTS_MAX); i++) {
    const seg = segments[i];
    if (!seg || typeof seg !== 'object') continue;
    const text = String(seg.text || '').trim().slice(0, BLUEPRINT_LIMITS.SEGMENT_TEXT_MAX);
    if (!text) continue;
    const rawPause = Number(seg.pauseBeforeMs);
    const pauseBeforeMs = Number.isFinite(rawPause)
      ? Math.max(0, Math.min(BLUEPRINT_LIMITS.PAUSE_MAX_MS, Math.round(rawPause)))
      : 0;
    out.push({ text, pauseBeforeMs });
  }
  return out;
}

export function sanitizeConversationFields({ title, preview, messageCount }) {
  const safeTitle =
    String(title || '').replace(/\s+/g, ' ').trim().slice(0, BLUEPRINT_LIMITS.TITLE_MAX) ||
    'Untitled Conversation';
  const safePreview = String(preview || '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, BLUEPRINT_LIMITS.PREVIEW_MAX);
  const rawCount = Number(messageCount);
  const safeCount = Number.isFinite(rawCount)
    ? Math.max(0, Math.min(BLUEPRINT_LIMITS.MESSAGE_COUNT_MAX, Math.floor(rawCount)))
    : 0;
  return {
    title: safeTitle,
    preview: safePreview,
    messageCount: safeCount,
  };
}

export function sanitizeMessageFields({ id, role, text, metaText, audioMode, segments, createdAtMs }) {
  const safeId = isValidEntityId(id) ? id : generateEntityId('msg');
  const safeRole = BLUEPRINT_LIMITS.ALLOWED_ROLES.includes(role) ? role : 'user';
  const safeText =
    String(text || '').trim().slice(0, BLUEPRINT_LIMITS.MESSAGE_TEXT_MAX) || '(empty)';
  const safeMeta = String(metaText || '').trim().slice(0, BLUEPRINT_LIMITS.META_TEXT_MAX);
  const safeAudioMode = BLUEPRINT_LIMITS.ALLOWED_AUDIO_MODES.includes(audioMode) ? audioMode : '';
  const safeSegments = sanitizeSegments(segments);
  const safeCreatedAt = Number.isFinite(Number(createdAtMs)) ? Number(createdAtMs) : Date.now();

  const record = {
    id: safeId,
    role: safeRole,
    text: safeText,
    metaText: safeMeta,
    audioMode: safeAudioMode,
    createdAtMs: safeCreatedAt,
  };
  if (safeSegments.length > 0) {
    record.segments = safeSegments;
  }
  return record;
}

export function formatRelativeTime(timestampMs, nowMs = Date.now()) {
  const diffSec = Math.max(0, Math.floor((nowMs - Number(timestampMs || nowMs)) / 1000));
  if (diffSec < 45) return 'Just now';
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  if (diffDay < 7) return `${diffDay}d ago`;
  return new Date(timestampMs).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

export class ConversationHistoryStore {
  /**
   * @param {string} [storageKey]
   * @param {{ getItem(key: string): string | null; setItem(key: string, value: string): void } | null} [storageBackend]
   */
  constructor(storageKey = 'sva_studio_conversations_v1', storageBackend = null) {
    this.storageKey = storageKey;
    this.storage = storageBackend;
    this.conversations = [];
    this.load();
  }

  load() {
    if (!this.storage) {
      this.conversations = [];
      return;
    }
    try {
      const raw = this.storage.getItem(this.storageKey);
      if (!raw) {
        this.conversations = [];
        return;
      }
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) {
        this.conversations = [];
        return;
      }
      this.conversations = parsed
        .filter((c) => c && typeof c === 'object' && isValidEntityId(c.id))
        .map((c) => {
          const msgs = Array.isArray(c.messages)
            ? c.messages.map((m) => sanitizeMessageFields(m))
            : [];
          const fields = sanitizeConversationFields({
            title: c.title,
            preview: c.preview || (msgs[msgs.length - 1]?.text ?? ''),
            messageCount: Math.max(msgs.length, Number(c.messageCount || 0)),
          });
          return {
            id: c.id,
            title: fields.title,
            preview: fields.preview,
            messageCount: fields.messageCount,
            createdAtMs: Number(c.createdAtMs || Date.now()),
            updatedAtMs: Number(c.updatedAtMs || c.createdAtMs || Date.now()),
            syncedToCloud: Boolean(c.syncedToCloud),
            messagesLoaded: c.messagesLoaded !== false,
            messages: msgs,
          };
        })
        .sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    } catch (_) {
      this.conversations = [];
    }
  }

  persist() {
    if (!this.storage) return;
    try {
      this.storage.setItem(this.storageKey, JSON.stringify(this.conversations));
    } catch (_) {
      // Ignore storage quota errors cleanly
    }
  }

  list(searchQuery = '') {
    const q = String(searchQuery || '').trim().toLowerCase();
    const sorted = [...this.conversations].sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    if (!q) return sorted;
    return sorted.filter((conv) => {
      if (conv.title.toLowerCase().includes(q)) return true;
      if (conv.preview.toLowerCase().includes(q)) return true;
      return conv.messages.some((m) => m.text.toLowerCase().includes(q));
    });
  }

  get(conversationId) {
    return this.conversations.find((c) => c.id === conversationId) || null;
  }

  createConversation(firstMessageText, nowMs = Date.now()) {
    const id = generateEntityId('conv');
    const fields = sanitizeConversationFields({
      title: deriveConversationTitle(firstMessageText),
      preview: firstMessageText,
      messageCount: 0,
    });
    const conv = {
      id,
      title: fields.title,
      preview: fields.preview,
      messageCount: 0,
      createdAtMs: nowMs,
      updatedAtMs: nowMs,
      syncedToCloud: false,
      messagesLoaded: true,
      messages: [],
    };
    this.conversations.unshift(conv);
    this.persist();
    return conv;
  }

  appendMessages(conversationId, rawMessages, nowMs = Date.now()) {
    const conv = this.get(conversationId);
    if (!conv) return null;
    const sanitized = rawMessages.map((m, i) =>
      sanitizeMessageFields({ ...m, createdAtMs: m.createdAtMs ?? nowMs + i }),
    );
    for (const msg of sanitized) {
      if (!conv.messages.some((existing) => existing.id === msg.id)) {
        conv.messages.push(msg);
      }
    }
    const lastMsg = conv.messages[conv.messages.length - 1];
    const fields = sanitizeConversationFields({
      title:
        conv.title === 'Untitled Conversation' && sanitized[0]
          ? deriveConversationTitle(sanitized[0].text)
          : conv.title,
      preview: lastMsg ? lastMsg.text : conv.preview,
      messageCount: conv.messages.length,
    });
    conv.title = fields.title;
    conv.preview = fields.preview;
    conv.messageCount = fields.messageCount;
    conv.updatedAtMs = nowMs;
    conv.messagesLoaded = true;
    this.conversations.sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    this.persist();
    return { conversation: conv, addedMessages: sanitized };
  }

  rename(conversationId, nextTitle, nowMs = Date.now()) {
    const conv = this.get(conversationId);
    if (!conv) return null;
    const trimmed = String(nextTitle || '').replace(/\s+/g, ' ').trim();
    if (!trimmed) return null;
    const fields = sanitizeConversationFields({
      title: trimmed,
      preview: conv.preview,
      messageCount: conv.messageCount,
    });
    conv.title = fields.title;
    conv.updatedAtMs = nowMs;
    this.conversations.sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    this.persist();
    return conv;
  }

  delete(conversationId) {
    const idx = this.conversations.findIndex((c) => c.id === conversationId);
    if (idx === -1) return false;
    this.conversations.splice(idx, 1);
    this.persist();
    return true;
  }

  setMessages(conversationId, remoteMessages) {
    const conv = this.get(conversationId);
    if (!conv) return null;
    const sanitized = remoteMessages
      .map((m) => sanitizeMessageFields(m))
      .sort((a, b) => a.createdAtMs - b.createdAtMs);
    conv.messages = sanitized;
    conv.messageCount = Math.max(conv.messageCount, sanitized.length);
    conv.messagesLoaded = true;
    this.persist();
    return conv;
  }

  markSynced(conversationId) {
    const conv = this.get(conversationId);
    if (!conv) return;
    conv.syncedToCloud = true;
    this.persist();
  }

  mergeRemoteConversations(remoteSummaries) {
    const byId = new Map(this.conversations.map((c) => [c.id, c]));
    for (const remote of remoteSummaries) {
      if (!remote || !isValidEntityId(remote.id)) continue;
      const existing = byId.get(remote.id);
      const fields = sanitizeConversationFields({
        title: remote.title,
        preview: remote.preview,
        messageCount: remote.messageCount,
      });
      if (!existing) {
        byId.set(remote.id, {
          id: remote.id,
          title: fields.title,
          preview: fields.preview,
          messageCount: fields.messageCount,
          createdAtMs: Number(remote.createdAtMs || Date.now()),
          updatedAtMs: Number(remote.updatedAtMs || Date.now()),
          syncedToCloud: true,
          messagesLoaded: false,
          messages: [],
        });
      } else {
        // Keep newest metadata while preserving already-loaded messages if counts match
        if (Number(remote.updatedAtMs || 0) >= existing.updatedAtMs) {
          existing.title = fields.title;
          existing.preview = fields.preview;
          existing.updatedAtMs = Number(remote.updatedAtMs || existing.updatedAtMs);
        }
        if (fields.messageCount > existing.messages.length) {
          existing.messagesLoaded = false;
        }
        existing.messageCount = Math.max(existing.messageCount, fields.messageCount);
        existing.syncedToCloud = true;
      }
    }
    this.conversations = Array.from(byId.values()).sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    this.persist();
    return this.conversations;
  }

  getUnsyncedConversations(maxItems = 25) {
    return this.conversations
      .filter((c) => !c.syncedToCloud && c.messages.length > 0)
      .slice(0, maxItems);
  }

  exportPayload() {
    return {
      exportedAt: new Date().toISOString(),
      app: 'SVA Studio',
      conversationCount: this.conversations.length,
      conversations: this.conversations.map((c) => ({
        id: c.id,
        title: c.title,
        createdAt: new Date(c.createdAtMs).toISOString(),
        updatedAt: new Date(c.updatedAtMs).toISOString(),
        messageCount: c.messages.length,
        messages: c.messages,
      })),
    };
  }
}
