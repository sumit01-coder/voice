# SVA Studio Conversation History — Security Specification (Phase 0)

## 1. Data Invariants
1. **Strict Ownership**: Every `Conversation` and `Message` belongs to a single Firebase Auth UID (`ownerId == request.auth.uid`). No user can read, list, create, update, or delete another user's conversation or messages.
2. **Verified Identity on Writes**: All writes require `request.auth != null && request.auth.token.email_verified == true`.
3. **Master Gate**: Every `Message` under `/conversations/{conversationId}/messages/{messageId}` must belong to an existing parent conversation whose `ownerId == request.auth.uid` (verified via `get()` / `getAfter()`), and `message.conversationId == conversationId`.
4. **Immutability**: `ownerId` and `createdAt` can never be altered after creation. `Message` documents are append-only (`allow update: if false;`).
5. **Temporal Integrity**: `createdAt == request.time` on create; `updatedAt == request.time` on create and update.
6. **Strict Schema & Bounds**: Every string has an explicit `.size()` bound (`title <= 160`, `preview <= 300`, `text <= 4000`, `metaText <= 200`, IDs `<= 128` matching `^[a-zA-Z0-9_\\-]+$`), optional `segments` array is strictly capped at `<= 25` map entries, and ghost/shadow fields are rejected via `hasAll()` + `hasOnly()`.
7. **Zero PII in Firestore**: No email, phone number, or address fields are persisted in Firestore documents.

## 2. The "Dirty Dozen" Adversarial Payloads
All 12 payloads below MUST evaluate to **PERMISSION_DENIED**:

1. **Unauthenticated Read/Write**: `auth = null` attempting `get`, `list`, or `create` on `/conversations/conv_1`.
2. **Unverified Email Spoof**: `auth = { uid: "u1", token: { email_verified: false } }` attempting `create` on `/conversations/conv_1`.
3. **Cross-User Identity Spoofing**: `auth = { uid: "u1", token: { email_verified: true } }` creating `/conversations/conv_1` with `{ ownerId: "u2", ... }`.
4. **Shadow / Ghost Field Injection**: Creating `/conversations/conv_1` with an extra field `{ ..., isAdmin: true }`.
5. **ID Poisoning**: Creating `/conversations/../../evil$id!` (fails `^[a-zA-Z0-9_\\-]+$` or length > 128).
6. **Denial-of-Wallet String Overflow**: Creating `/conversations/conv_1` with `title` of 500 characters (`> 160`) or `Message.text` of 5000 characters (`> 4000`).
7. **Client Timestamp Tampering**: Creating `/conversations/conv_1` with `createdAt != request.time`.
8. **Immutable Field Mutation**: Updating `/conversations/conv_1` to change `ownerId` or `createdAt`.
9. **Unauthorized Update Field / Value Poisoning**: Updating `/conversations/conv_1` with `title: 12345` (non-string) or `messageCount: -5` or ghost field `role: "admin"`.
10. **Orphaned Message / Master Gate Bypass**: Creating `/conversations/other_users_conv/messages/msg_1` where parent conversation does not exist or belongs to `"u2"`.
11. **Unbounded or Malformed Segments Array**: Creating a `Message` with `segments` containing 30 items (`> 25`) or a non-map element `["invalid"]`.
12. **Message Mutation & Cross-User List Scraping**: Attempting `update` on `/conversations/conv_1/messages/msg_1` (messages are immutable) or `list` on `/conversations` returning documents where `resource.data.ownerId != request.auth.uid`.
