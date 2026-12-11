/**
 * Browser Firebase Auth + Firestore Cloud Sync for SVA Studio conversation history.
 * Uses Zero-Build CDN ESM SDK v11.4.0 with explicit firestoreDatabaseId,
 * mandatory startup connection probe, and structured OperationType error reporting.
 */

import { initializeApp } from 'https://www.gstatic.com/firebasejs/11.4.0/firebase-app.js';
import {
  getAuth,
  GoogleAuthProvider,
  onAuthStateChanged,
  signInWithPopup,
  signOut,
} from 'https://www.gstatic.com/firebasejs/11.4.0/firebase-auth.js';
import {
  collection,
  doc,
  getDocFromServer,
  getDocs,
  getFirestore,
  limit,
  query,
  serverTimestamp,
  updateDoc,
  where,
  writeBatch,
} from 'https://www.gstatic.com/firebasejs/11.4.0/firebase-firestore.js';

import {
  isValidEntityId,
  sanitizeConversationFields,
  sanitizeMessageFields,
} from './historyStore.js';

export const OperationType = Object.freeze({
  CREATE: 'create',
  UPDATE: 'update',
  DELETE: 'delete',
  LIST: 'list',
  GET: 'get',
  WRITE: 'write',
});

let app = null;
let db = null;
let auth = null;
let googleProvider = null;
let initPromise = null;

function handleFirestoreError(error, operationType, path) {
  const user = auth?.currentUser;
  const errInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: user?.uid ?? null,
      email: user?.email ?? null,
      emailVerified: user?.emailVerified ?? null,
      isAnonymous: user?.isAnonymous ?? null,
      tenantId: user?.tenantId ?? null,
      providerInfo:
        user?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) || [],
    },
    operationType,
    path,
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

async function testConnection() {
  if (!db) return;
  try {
    await getDocFromServer(doc(db, 'test', 'connection'));
  } catch (error) {
    if (error instanceof Error && error.message.includes('the client is offline')) {
      console.error('Please check your Firebase configuration.');
    }
  }
}

function timestampToMs(val, fallback = Date.now()) {
  if (!val) return fallback;
  if (typeof val.toMillis === 'function') return val.toMillis();
  if (typeof val.seconds === 'number') return val.seconds * 1000;
  return fallback;
}

export async function initFirebaseHistory() {
  if (initPromise) return initPromise;
  initPromise = (async () => {
    try {
      const res = await fetch('/firebase-applet-config.json');
      if (!res.ok) return { ready: false, reason: 'Firebase config unavailable' };
      const cfg = await res.json();
      if (!cfg || !cfg.apiKey || !cfg.projectId || !cfg.firestoreDatabaseId) {
        return { ready: false, reason: 'Incomplete Firebase config' };
      }
      app = initializeApp(cfg);
      // CRITICAL: Pass firestoreDatabaseId explicitly (never rely on default)
      db = getFirestore(app, cfg.firestoreDatabaseId);
      auth = getAuth(app);
      googleProvider = new GoogleAuthProvider();
      testConnection();
      return { ready: true, auth, db };
    } catch (err) {
      return {
        ready: false,
        reason: err instanceof Error ? err.message : 'Firebase unavailable',
      };
    }
  })();
  return initPromise;
}

export function subscribeToAuth(callback) {
  if (!auth) return () => {};
  return onAuthStateChanged(auth, (user) => {
    callback(user || null);
  });
}

export async function signInWithGoogle() {
  await initFirebaseHistory();
  if (!auth || !googleProvider) {
    throw new Error('Cloud sync is not configured.');
  }
  const cred = await signInWithPopup(auth, googleProvider);
  return cred.user;
}

export async function signOutFromGoogle() {
  if (!auth) return;
  await signOut(auth);
}

export async function fetchCloudConversations(uid) {
  if (!db || !uid) return [];
  const path = 'conversations';
  try {
    const q = query(collection(db, path), where('ownerId', '==', uid), limit(100));
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        title: data.title || 'Untitled Conversation',
        preview: data.preview || '',
        messageCount: Number(data.messageCount || 0),
        createdAtMs: timestampToMs(data.createdAt),
        updatedAtMs: timestampToMs(data.updatedAt),
        syncedToCloud: true,
      };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function fetchCloudMessages(uid, conversationId) {
  if (!db || !uid || !isValidEntityId(conversationId)) return [];
  const path = `conversations/${conversationId}/messages`;
  try {
    const q = query(collection(db, path), where('ownerId', '==', uid), limit(200));
    const snap = await getDocs(q);
    return snap.docs
      .map((d) => {
        const data = d.data();
        return sanitizeMessageFields({
          id: d.id,
          role: data.role,
          text: data.text,
          metaText: data.metaText || '',
          audioMode: data.audioMode || '',
          segments: data.segments,
          createdAtMs: timestampToMs(data.createdAt),
        });
      })
      .sort((a, b) => a.createdAtMs - b.createdAtMs);
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function saveConversationTurnToCloud(uid, conversation, newMessages, isNewConversation) {
  if (!db || !uid || !conversation || !isValidEntityId(conversation.id)) return;
  const convPath = `conversations/${conversation.id}`;
  const fields = sanitizeConversationFields({
    title: conversation.title,
    preview: conversation.preview,
    messageCount: conversation.messageCount,
  });

  try {
    const batch = writeBatch(db);
    const convRef = doc(db, 'conversations', conversation.id);
    if (isNewConversation) {
      batch.set(convRef, {
        ownerId: uid,
        title: fields.title,
        preview: fields.preview,
        messageCount: fields.messageCount,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    } else {
      batch.update(convRef, {
        title: fields.title,
        preview: fields.preview,
        messageCount: fields.messageCount,
        updatedAt: serverTimestamp(),
      });
    }

    for (const rawMsg of newMessages) {
      const msg = sanitizeMessageFields(rawMsg);
      const msgRef = doc(db, 'conversations', conversation.id, 'messages', msg.id);
      const payload = {
        ownerId: uid,
        conversationId: conversation.id,
        role: msg.role,
        text: msg.text,
        metaText: msg.metaText,
        audioMode: msg.audioMode,
        createdAt: serverTimestamp(),
      };
      if (Array.isArray(msg.segments) && msg.segments.length > 0) {
        payload.segments = msg.segments;
      }
      batch.set(msgRef, payload);
    }

    await batch.commit();
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, convPath);
  }
}

export async function renameCloudConversation(uid, conversationId, newTitle) {
  if (!db || !uid || !isValidEntityId(conversationId)) return;
  const path = `conversations/${conversationId}`;
  const fields = sanitizeConversationFields({
    title: newTitle,
    preview: '',
    messageCount: 0,
  });
  try {
    await updateDoc(doc(db, 'conversations', conversationId), {
      title: fields.title,
      updatedAt: serverTimestamp(),
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.UPDATE, path);
  }
}

export async function deleteCloudConversation(uid, conversationId) {
  if (!db || !uid || !isValidEntityId(conversationId)) return;
  const msgPath = `conversations/${conversationId}/messages`;
  try {
    const q = query(collection(db, msgPath), where('ownerId', '==', uid), limit(200));
    const snap = await getDocs(q);
    const batch = writeBatch(db);
    snap.docs.forEach((d) => batch.delete(d.ref));
    batch.delete(doc(db, 'conversations', conversationId));
    await batch.commit();
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, `conversations/${conversationId}`);
  }
}
