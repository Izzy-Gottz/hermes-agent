import path from 'path';
import { mkdirSync, writeFileSync, readdirSync, unlinkSync } from 'fs';
import { randomBytes } from 'crypto';
import { format } from 'util';

export const MIME_MAP = {
  jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png',
  webp: 'image/webp', gif: 'image/gif',
  mp4: 'video/mp4', mov: 'video/quicktime', avi: 'video/x-msvideo',
  mkv: 'video/x-matroska', '3gp': 'video/3gpp',
  pdf: 'application/pdf',
  doc: 'application/msword',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  xlsx: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
};

export function normalizeWhatsAppId(value) {
  if (!value) return '';
  // Baileys reports the bot's own ids device-qualified (`<user>:<device>@lid`), while
  // inbound mentionedJid / contextInfo.participant are not. Drop the suffix so both
  // forms compare equal; the old `':' -> '@'` swap produced `<user>@<device>@lid`,
  // which never matched and silently broke @mention / reply-to-bot gating in groups.
  return String(value).replace(/:\d+(?=@)/, '').replace(/:\d+$/, '');
}

function unwrapMessageEnvelopes(content) {
  let cur = content;
  // Envelopes nest (ephemeral wrapping viewOnce wrapping the payload); peel
  // until an inner message is reached so nested quotes resolve too.
  for (let i = 0; i < 8 && cur; i++) {
    const next =
      cur.ephemeralMessage?.message ??
      cur.viewOnceMessage?.message ??
      cur.viewOnceMessageV2?.message ??
      cur.documentWithCaptionMessage?.message;
    if (next === undefined) break;
    cur = next;
  }
  return cur;
}

export function getMessageContent(msg) {
  const raw = msg?.message || {};
  const content = unwrapMessageEnvelopes(raw);
  // A peeled envelope returns its inner message immediately: the payload
  // shape (template/buttons/list/etc.) applies to unenveloped messages.
  if (content !== raw) return content;
  if (content.templateMessage?.hydratedTemplate) return content.templateMessage.hydratedTemplate;
  if (content.buttonsMessage) return content.buttonsMessage;
  if (content.listMessage) return content.listMessage;
  return content;
}

export function getContextInfo(messageContent) {
  if (!messageContent || typeof messageContent !== 'object') return {};
  for (const value of Object.values(messageContent)) {
    if (value && typeof value === 'object' && value.contextInfo) {
      return value.contextInfo;
    }
  }
  return {};
}

export function createBoundedMessageStore(limit = 512) {
  const byId = new Map();

  function remember(msg) {
    const id = msg?.key?.id;
    if (!id) return;
    byId.delete(id);
    byId.set(id, msg);
    while (byId.size > limit) {
      const oldest = byId.keys().next().value;
      byId.delete(oldest);
    }
  }

  function get(id) {
    if (!id || !byId.has(id)) return null;
    const msg = byId.get(id);
    byId.delete(id);
    byId.set(id, msg);
    return msg;
  }

  return { remember, get };
}

/**
 * Bounded cache of the already-downloaded media (and plain text) for
 * recently seen inbound messages, keyed by "chatId:messageId".
 *
 * When a user replies to an earlier message, Baileys' contextInfo.quotedMessage
 * only carries a thumbnail-sized stub for media (or nothing at all for an
 * uncaptioned attachment) — never a way to re-fetch the full original file.
 * Without this cache, replying to a photo/video/document/voice note with no
 * caption gives the agent no text and no media reference: it looks like the
 * message never had an attachment. Since extractBridgeEvent already downloads
 * and caches the media for every inbound message as it arrives, remembering
 * that outcome here lets a later reply resolve the original file path.
 */
export function createQuotedMediaCache(limit = 512) {
  const byKey = new Map();

  function key(chatId, messageId) {
    return `${chatId || ''}:${messageId || ''}`;
  }

  function remember(chatId, messageId, payload) {
    if (!messageId) return;
    const k = key(chatId, messageId);
    byKey.delete(k);
    byKey.set(k, payload);
    while (byKey.size > limit) {
      const oldest = byKey.keys().next().value;
      byKey.delete(oldest);
    }
  }

  function get(chatId, messageId) {
    if (!messageId) return null;
    return byKey.get(key(chatId, messageId)) || null;
  }

  return { remember, get };
}

export function pollCreationMessageSecret(pollCreation) {
  return pollCreation?.message?.messageContextInfo?.messageSecret
    || pollCreation?.messageContextInfo?.messageSecret
    || null;
}

function uniqueStrings(values) {
  const seen = new Set();
  const out = [];
  for (const value of values || []) {
    const text = String(value || '').trim();
    if (!text || seen.has(text)) continue;
    seen.add(text);
    out.push(text);
  }
  return out;
}

export function pollUpdateForAggregation({
  pollUpdateMessage,
  pollUpdateMessageKey,
  pollCreation,
  decryptPollVote,
  getKeyAuthor,
  meId = 'me',
  pollCreatorJids = [],
  voterJids = [],
}) {
  if (!pollUpdateMessage) return null;
  const updateKey = pollUpdateMessage.pollUpdateMessageKey
    || pollUpdateMessageKey
    || pollUpdateMessage.key;
  if (!updateKey) return null;

  if (pollUpdateMessage.vote?.selectedOptions) {
    return {
      pollUpdateMessageKey: updateKey,
      vote: pollUpdateMessage.vote,
      senderTimestampMs: pollUpdateMessage.senderTimestampMs,
    };
  }

  const creationKey = pollUpdateMessage.pollCreationMessageKey;
  const secret = pollCreationMessageSecret(pollCreation);
  if (
    !creationKey?.id
    || !secret
    || !pollUpdateMessage.vote?.encPayload
    || !pollUpdateMessage.vote?.encIv
    || typeof decryptPollVote !== 'function'
    || typeof getKeyAuthor !== 'function'
  ) {
    return null;
  }

  // Baileys poll decryption keys include both creator and voter JIDs.  On
  // WhatsApp LID chats, the poll creator can be the linked-device LID even
  // when sock.user.id is the classic @s.whatsapp.net JID.  Try the exact
  // candidates the live bridge knows before falling back to the generic helper.
  const creatorCandidates = uniqueStrings([
    ...pollCreatorJids,
    getKeyAuthor(creationKey, meId),
  ]);
  const voterCandidates = uniqueStrings([
    ...voterJids,
    getKeyAuthor(updateKey, meId),
  ]);

  let lastError = null;
  for (const pollCreatorJid of creatorCandidates) {
    for (const voterJid of voterCandidates) {
      try {
        const vote = decryptPollVote(pollUpdateMessage.vote, {
          pollCreatorJid,
          pollMsgId: creationKey.id,
          pollEncKey: secret,
          voterJid,
        });
        return {
          pollUpdateMessageKey: updateKey,
          vote,
          senderTimestampMs: pollUpdateMessage.senderTimestampMs,
        };
      } catch (err) {
        lastError = err;
      }
    }
  }
  if (lastError) throw lastError;
  return null;
}

export function addMentions(payload, mentions) {
  if (payload && Array.isArray(mentions) && mentions.length > 0) {
    payload.mentions = mentions;
  }
  return payload;
}

export function buildTextSendPayload(text, { replyTo, messageStore, mentions } = {}) {
  const content = addMentions({ text }, mentions);
  const options = {};
  const quoted = messageStore?.get(replyTo);
  if (quoted?.key && quoted?.message) {
    // Baileys expects quoted messages as sendMessage options, not inside the
    // message content payload. Keeping this split avoids silently sending a
    // literal/ignored `quoted` field instead of a native WhatsApp reply.
    options.quoted = quoted;
  }
  return { content, options };
}

export function buildLocationPayload({ latitude, longitude, name, address } = {}) {
  const lat = Number(latitude);
  const lon = Number(longitude);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    throw new Error('latitude and longitude must be numbers');
  }
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) {
    throw new Error('latitude/longitude out of range');
  }

  const location = {
    degreesLatitude: lat,
    degreesLongitude: lon,
  };
  if (name) location.name = String(name);
  if (address) location.address = String(address);
  return { location };
}

function textFromQuotedMessage(quotedMessage) {
  const content = unwrapMessageEnvelopes(quotedMessage);
  if (!content) return '';
  if (content.conversation) return content.conversation;
  if (content.extendedTextMessage?.text) return content.extendedTextMessage.text;
  if (content.imageMessage?.caption) return content.imageMessage.caption;
  if (content.videoMessage?.caption) return content.videoMessage.caption;
  if (content.documentMessage?.caption) return content.documentMessage.caption;
  if (content.documentMessage?.fileName) return `[Document: ${content.documentMessage.fileName}]`;
  if (content.locationMessage) return formatLocationText(content.locationMessage, false);
  if (content.contactMessage) return formatContactText(content.contactMessage);
  if (content.pollCreationMessage) return formatPollText(content.pollCreationMessage);
  return '';
}

function mediaExtForMime(mime, fallback) {
  const normalized = String(mime || '').split(';', 1)[0].toLowerCase();
  const extMap = {
    'image/jpeg': '.jpg',
    'image/png': '.png',
    'image/webp': '.webp',
    'image/gif': '.gif',
    'video/mp4': '.mp4',
    'video/quicktime': '.mov',
    'video/x-matroska': '.mkv',
    'audio/ogg': '.ogg',
    'audio/mp4': '.m4a',
    'audio/mpeg': '.mp3',
    'application/pdf': '.pdf',
  };
  return extMap[normalized] || fallback;
}

function defaultWriteMediaFile({ buffer, dir, prefix, ext, fileName }) {
  mkdirSync(dir, { recursive: true });
  let safeName = fileName ? `_${path.basename(fileName).replace(/[^a-zA-Z0-9._-]/g, '_')}` : '';
  if (safeName && ext && !path.extname(safeName)) {
    safeName = `${safeName}${ext}`;
  }
  const filePath = path.join(dir, `${prefix}_${randomBytes(6).toString('hex')}${safeName || ext}`);
  writeFileSync(filePath, buffer);
  return filePath;
}

function formatLocationText(location, isLive) {
  const name = location.name || location.address || '';
  const lat = location.degreesLatitude ?? location.latitude;
  const lng = location.degreesLongitude ?? location.longitude;
  const kind = isLive ? 'Live location' : 'Location';
  const coords = lat !== undefined && lng !== undefined ? `${lat},${lng}` : '';
  return `[${kind}: ${[name, coords].filter(Boolean).join(' ')}]`;
}

function locationMetadata(location, isLive) {
  return {
    name: location.name || '',
    address: location.address || '',
    latitude: location.degreesLatitude ?? location.latitude ?? null,
    longitude: location.degreesLongitude ?? location.longitude ?? null,
    isLive,
  };
}

function formatContactText(contact) {
  const name = contact.displayName || contact.vcard?.match(/FN:(.+)/)?.[1] || 'unknown';
  const phone = contact.vcard?.match(/TEL[^:]*:(.+)/)?.[1] || '';
  return `[Contact: ${[name, phone].filter(Boolean).join(' ')}]`;
}

function formatContactsText(contacts) {
  const names = contacts.map(c => c.displayName).filter(Boolean);
  return `[Contacts: ${names.join(', ') || contacts.length}]`;
}

function formatReactionText(reaction) {
  const emoji = reaction.text || '';
  const target = reaction.key?.id || '';
  return `[Reaction: ${emoji}${target ? ` to ${target}` : ''}]`;
}

function pollOptions(poll) {
  return (poll.options || [])
    .map(option => option.optionName || option.name)
    .filter(Boolean);
}

function formatPollText(poll) {
  const question = poll.name || poll.title || 'poll';
  const options = pollOptions(poll);
  return `[Poll: ${question}${options.length ? ` Options: ${options.join(', ')}` : ''}]`;
}

function formatPollUpdateText(update) {
  const target = update.pollCreationMessageKey?.id || update.key?.id || '';
  return `[Poll update${target ? `: ${target}` : ''}]`;
}

/**
 * Append a visible note for media that failed to download, so the agent knows
 * something was sent rather than silently losing the attachment. Returns
 * `content` unchanged when nothing failed. (Port of nanoclaw#2895.)
 */
export function appendMediaFailureNote(content, failures) {
  if (!failures || failures.length === 0) return content;
  const note = failures.map((t) => `[${t} could not be downloaded]`).join(' ');
  return content ? `${content}\n${note}` : note;
}

export async function extractBridgeEvent({
  msg,
  chatId,
  senderId,
  senderNumber,
  botIds = [],
  isGroup = false,
  downloadMedia,
  writeMediaFile,
  cacheDirs = {},
  lookupQuotedMedia,
}) {
  const messageContent = getMessageContent(msg);
  const contextInfo = getContextInfo(messageContent);
  const mentionedIds = Array.from(new Set((contextInfo?.mentionedJid || []).map(normalizeWhatsAppId).filter(Boolean)));
  const quotedMessageId = contextInfo?.stanzaId || null;
  const quotedParticipant = normalizeWhatsAppId(contextInfo?.participant || '') || null;
  const quotedRemoteJid = normalizeWhatsAppId(contextInfo?.remoteJid || '') || null;
  const hasQuotedMessage = !!contextInfo?.quotedMessage;
  let quotedText = textFromQuotedMessage(contextInfo?.quotedMessage);
  let quotedMediaUrls = [];
  let quotedMediaType = '';

  // contextInfo.quotedMessage only ever carries a thumbnail-sized stub for
  // media (or nothing for an uncaptioned attachment) — never a way to
  // re-fetch the original file. Resolve the quoted message's already-cached
  // media (downloaded when it first arrived) via lookupQuotedMedia so a
  // reply to an uncaptioned photo/video/document/voice note still gives the
  // agent the original file, not just silence.
  if (quotedMessageId && typeof lookupQuotedMedia === 'function') {
    const original = lookupQuotedMedia(quotedRemoteJid || chatId, quotedMessageId);
    if (original) {
      if (original.hasMedia && original.mediaUrls?.length) {
        quotedMediaUrls = original.mediaUrls;
        quotedMediaType = original.mediaType || '';
        if (!quotedText) {
          quotedText = {
            image: 'sent an image',
            video: 'sent a video',
            gif: 'sent a GIF',
            audio: 'sent an audio message',
            ptt: 'sent a voice message',
            document: 'sent a document',
            sticker: 'sent a sticker',
          }[original.mediaType] || 'sent media';
        }
      } else if (original.body && !quotedText) {
        quotedText = original.body;
      }
    }
  }

  let body = '';
  let hasMedia = false;
  let mediaType = '';
  let mime = '';
  let fileName = '';
  let nativeType = '';
  const mediaUrls = [];
  const nativeMetadata = {};

  const mediaFailures = [];

  const saveMedia = async ({ mediaMessage, dir, prefix, fallbackExt, fileName: name, type }) => {
    if (!downloadMedia) return;
    try {
      const buf = await downloadMedia(msg);
      const ext = mediaExtForMime(mediaMessage?.mimetype, fallbackExt);
      const writer = writeMediaFile || defaultWriteMediaFile;
      const saved = await writer({ buffer: buf, dir, prefix, ext, fileName: name });
      if (saved) mediaUrls.push(saved);
    } catch (err) {
      // A failed CDN fetch (expired media URL, transient network error) must
      // never reject out of extractBridgeEvent — that would drop this message
      // AND every remaining message in the same upsert batch. Record the
      // failure so the agent is told media was sent instead of losing it
      // silently. (Port of nanoclaw#2895's never-silently-drop guarantee; the
      // reuploadRequest recovery half is already wired in bridge.js.)
      mediaFailures.push(type || 'media');
      try {
        console.warn(`[bridge] failed to download inbound ${type || 'media'}:`, err?.message || err);
      } catch {}
    }
  };

  if (messageContent.conversation) {
    body = messageContent.conversation;
    nativeType = 'conversation';
  } else if (messageContent.extendedTextMessage?.text) {
    body = messageContent.extendedTextMessage.text;
    nativeType = 'extendedTextMessage';
  } else if (messageContent.imageMessage) {
    const item = messageContent.imageMessage;
    body = item.caption || '';
    hasMedia = true;
    mediaType = 'image';
    nativeType = 'imageMessage';
    mime = item.mimetype || 'image/jpeg';
    await saveMedia({ mediaMessage: item, dir: cacheDirs.image, prefix: 'img', fallbackExt: '.jpg', type: 'image' });
  } else if (messageContent.videoMessage) {
    const item = messageContent.videoMessage;
    body = item.caption || '';
    hasMedia = true;
    mediaType = item.gifPlayback ? 'gif' : 'video';
    nativeType = 'videoMessage';
    mime = item.mimetype || 'video/mp4';
    nativeMetadata.video = { gifPlayback: !!item.gifPlayback };
    await saveMedia({ mediaMessage: item, dir: cacheDirs.document, prefix: 'vid', fallbackExt: '.mp4', type: mediaType });
  } else if (messageContent.audioMessage || messageContent.pttMessage) {
    const item = messageContent.pttMessage || messageContent.audioMessage;
    hasMedia = true;
    mediaType = item.ptt || messageContent.pttMessage ? 'ptt' : 'audio';
    nativeType = messageContent.pttMessage ? 'pttMessage' : 'audioMessage';
    mime = item.mimetype || 'audio/ogg';
    nativeMetadata.audio = { ptt: mediaType === 'ptt' };
    await saveMedia({ mediaMessage: item, dir: cacheDirs.audio, prefix: 'aud', fallbackExt: '.ogg', type: 'audio' });
  } else if (messageContent.documentMessage) {
    const item = messageContent.documentMessage;
    body = item.caption || '';
    hasMedia = true;
    mediaType = 'document';
    nativeType = 'documentMessage';
    mime = item.mimetype || 'application/octet-stream';
    fileName = item.fileName || 'document';
    await saveMedia({ mediaMessage: item, dir: cacheDirs.document, prefix: 'doc', fallbackExt: '.bin', fileName, type: 'document' });
  } else if (messageContent.stickerMessage) {
    hasMedia = true;
    mediaType = 'sticker';
    nativeType = 'stickerMessage';
    mime = messageContent.stickerMessage.mimetype || 'image/webp';
    body = '[Sticker]';
    nativeMetadata.sticker = {
      animated: !!messageContent.stickerMessage.isAnimated,
      mimetype: mime,
    };
    await saveMedia({ mediaMessage: messageContent.stickerMessage, dir: cacheDirs.image, prefix: 'sticker', fallbackExt: '.webp', type: 'sticker' });
  } else if (messageContent.locationMessage || messageContent.liveLocationMessage) {
    const isLive = !!messageContent.liveLocationMessage;
    const item = messageContent.liveLocationMessage || messageContent.locationMessage;
    mediaType = isLive ? 'live_location' : 'location';
    nativeType = isLive ? 'liveLocationMessage' : 'locationMessage';
    body = formatLocationText(item, isLive);
    nativeMetadata.location = locationMetadata(item, isLive);
  } else if (messageContent.contactMessage) {
    mediaType = 'contact';
    nativeType = 'contactMessage';
    body = formatContactText(messageContent.contactMessage);
    nativeMetadata.contact = {
      displayName: messageContent.contactMessage.displayName || '',
      vcard: messageContent.contactMessage.vcard || '',
    };
  } else if (messageContent.contactsArrayMessage) {
    const contacts = messageContent.contactsArrayMessage.contacts || [];
    mediaType = 'contacts';
    nativeType = 'contactsArrayMessage';
    body = formatContactsText(contacts);
    nativeMetadata.contacts = contacts.map(contact => ({
      displayName: contact.displayName || '',
      vcard: contact.vcard || '',
    }));
  } else if (messageContent.reactionMessage) {
    mediaType = 'reaction';
    nativeType = 'reactionMessage';
    body = formatReactionText(messageContent.reactionMessage);
    nativeMetadata.reaction = {
      text: messageContent.reactionMessage.text || '',
      messageId: messageContent.reactionMessage.key?.id || '',
      remoteJid: normalizeWhatsAppId(messageContent.reactionMessage.key?.remoteJid || ''),
      participant: normalizeWhatsAppId(messageContent.reactionMessage.key?.participant || ''),
    };
  } else if (messageContent.pollCreationMessage || messageContent.pollCreationMessageV2 || messageContent.pollCreationMessageV3) {
    const item = messageContent.pollCreationMessage || messageContent.pollCreationMessageV2 || messageContent.pollCreationMessageV3;
    mediaType = 'poll';
    nativeType = messageContent.pollCreationMessage ? 'pollCreationMessage' : messageContent.pollCreationMessageV2 ? 'pollCreationMessageV2' : 'pollCreationMessageV3';
    body = formatPollText(item);
    nativeMetadata.poll = {
      question: item.name || item.title || '',
      options: pollOptions(item),
      selectableCount: item.selectableOptionsCount || item.selectableCount || 1,
    };
  } else if (messageContent.pollUpdateMessage) {
    mediaType = 'poll_update';
    nativeType = 'pollUpdateMessage';
    body = formatPollUpdateText(messageContent.pollUpdateMessage);
    nativeMetadata.pollUpdate = messageContent.pollUpdateMessage;
  }

  // Surface failed downloads to the agent instead of silently losing the
  // attachment. Applied before the generic "[<type> received]" fallback so an
  // uncaptioned message whose download failed reads "[image could not be
  // downloaded]" rather than claiming the media arrived.
  body = appendMediaFailureNote(body, mediaFailures);

  if (hasMedia && !body) {
    body = `[${mediaType} received]`;
  }

  return {
    messageId: msg.key.id,
    chatId,
    senderId,
    senderName: msg.pushName || senderNumber,
    chatName: isGroup ? (chatId.split('@')[0]) : (msg.pushName || senderNumber),
    isGroup,
    body,
    hasMedia,
    mediaType,
    mime,
    fileName,
    nativeType,
    nativeMetadata,
    mediaUrls,
    mentionedIds,
    quotedMessageId,
    quotedParticipant,
    quotedRemoteJid,
    quotedText,
    quotedMediaUrls,
    quotedMediaType,
    hasQuotedMessage,
    botIds,
    readReceiptKey: {
      remoteJid: msg.key.remoteJid || chatId,
      id: msg.key.id,
      participant: msg.key.participant || senderId,
      fromMe: Boolean(msg.key.fromMe),
    },
    timestamp: msg.messageTimestamp,
  };
}

export function inferMediaType(ext) {
  if (['jpg', 'jpeg', 'png', 'webp', 'gif'].includes(ext)) return 'image';
  if (['mp4', 'mov', 'avi', 'mkv', '3gp'].includes(ext)) return 'video';
  if (['ogg', 'opus', 'mp3', 'wav', 'm4a'].includes(ext)) return 'audio';
  return 'document';
}

export function inboundReadReceiptKeys({ key, enabled }) {
  if (!enabled || !key || key.fromMe || !key.id || !key.remoteJid) return [];
  // Preserve participant for group messages: Baileys needs the original key.
  return [key];
}

// proto.WebMessageInfo.Status values (Baileys). PENDING is our own local state, never a receipt.
const DELIVERY_STATUS_NAMES = { 0: 'error', 2: 'server_ack', 3: 'delivered', 4: 'read', 5: 'played' };
const RECEIPT_TIMESTAMP_STATUS = [
  ['playedTimestamp', 'played'], ['readTimestamp', 'read'], ['receiptTimestamp', 'delivered'],
];

/**
 * Delivery/read status of a message Hermes sent, as a queue event for the adapter to log.
 * `messages.update` carries `update.status` for 1:1 chats; `message-receipt.update` carries a
 * per-recipient `receipt` for groups. Returns null for anything that is not a status change of
 * one of our own sends (`isOwnSend(id)`), so human messages on the linked phone are never logged.
 */
export function deliveryStatusEvent({ key, update, receipt, isOwnSend }) {
  if (!key?.fromMe || !key.id || !isOwnSend(key.id)) return null;
  let status;
  let at;
  let recipientId = '';
  if (receipt) {
    const hit = RECEIPT_TIMESTAMP_STATUS.find(([field]) => receipt[field]);
    if (!hit) return null;
    [, status] = hit;
    at = Number(receipt[hit[0]]) || 0;
    recipientId = normalizeWhatsAppId(receipt.userJid || '');
  } else {
    status = DELIVERY_STATUS_NAMES[update?.status];
    if (!status) return null;
    at = Number(update.messageTimestamp) || 0;
  }
  const event = {
    event: 'delivery_status',
    messageId: key.id,
    chatId: normalizeWhatsAppId(key.remoteJid || ''),
    status,
    timestamp: at || Math.floor(Date.now() / 1000),
  };
  if (recipientId) event.recipientId = recipientId;
  const error = status === 'error' ? update?.messageStubParameters?.[0] : undefined;
  if (error) event.error = String(error);
  return event;
}

export function mediaPayloadForFile({ buffer, filePath, mediaType, caption, fileName }) {
  const ext = filePath.toLowerCase().split('.').pop();
  const type = mediaType || inferMediaType(ext);
  if (type === 'image' && ext === 'gif') {
    // Pure helper fallback: do not lie and label raw GIF bytes as mp4.
    // The live bridge tries ffmpeg conversion to WhatsApp gifPlayback video
    // before it falls back to this regular image payload.
    return { image: buffer, caption: caption || undefined, mimetype: MIME_MAP[ext] || 'image/gif' };
  }
  switch (type) {
    case 'image':
      return { image: buffer, caption: caption || undefined, mimetype: MIME_MAP[ext] || 'image/jpeg' };
    case 'video':
      return { video: buffer, caption: caption || undefined, mimetype: MIME_MAP[ext] || 'video/mp4' };
    case 'document':
      return {
        document: buffer,
        fileName: fileName || path.basename(filePath),
        caption: caption || undefined,
        mimetype: MIME_MAP[ext] || 'application/octet-stream',
      };
    default:
      return null;
  }
}

export function buildPollPayload({ question, options, selectableCount = 1 }) {
  const cleanQuestion = String(question || '').trim();
  const cleanOptions = (options || []).map(option => String(option || '').trim()).filter(Boolean);
  if (!cleanQuestion) throw new Error('question is required');
  if (cleanOptions.length < 2) throw new Error('at least two poll options are required');
  if (cleanOptions.length > 12) throw new Error('at most 12 poll options are supported');
  const count = Math.max(1, Math.min(Number(selectableCount) || 1, cleanOptions.length));
  return {
    poll: {
      name: cleanQuestion,
      values: cleanOptions,
      selectableCount: count,
      messageSecret: randomBytes(32),
    },
  };
}

export function pollCreationMessageFromPayload(payload) {
  const poll = payload?.poll;
  if (!poll) return null;
  const values = Array.isArray(poll.values) ? poll.values : [];
  const options = values.map(value => String(value || '').trim()).filter(Boolean);
  if (!poll.name || options.length < 2) return null;
  const selectableOptionsCount = Math.max(1, Math.min(Number(poll.selectableCount) || 1, options.length));
  const message = {};
  if (poll.messageSecret) {
    message.messageContextInfo = { messageSecret: poll.messageSecret };
  }
  message[selectableOptionsCount === 1 ? 'pollCreationMessageV3' : 'pollCreationMessage'] = {
    name: String(poll.name),
    options: options.map(optionName => ({ optionName })),
    selectableOptionsCount,
  };
  return message;
}

/**
 * Reconnect scheduling guard. startSocket() awaits network I/O before it
 * creates a socket or registers event handlers, so a bare
 * `setTimeout(startSocket, ...)` has two unrecoverable failure modes: a
 * rejection is unhandled (crashes the process on modern Node), and a hang
 * leaves the bridge permanently disconnected with nothing left to retry.
 * Every (re)connect must go through the scheduler this returns.
 */
export function createReconnectScheduler(startFn, {
  retryDelayMs = 5000,
  log = console.log,
  setTimeoutFn = setTimeout,
} = {}) {
  function scheduleReconnect(delayMs) {
    setTimeoutFn(() => {
      Promise.resolve()
        .then(startFn)
        .catch((err) => {
          log(`⚠️  Reconnect failed (${err?.message || err}). Retrying in ${Math.round(retryDelayMs / 1000)}s...`);
          scheduleReconnect(retryDelayMs);
        });
    }, delayMs);
  }
  return scheduleReconnect;
}

/** Compare two `[major, minor, patch]` WhatsApp Web versions numerically. */
export function compareWaVersions(a, b) {
  for (let i = 0; i < Math.max(a.length, b.length); i += 1) {
    const diff = (a[i] || 0) - (b[i] || 0);
    if (diff !== 0) return diff;
  }
  return 0;
}

// Pair-only closes a reconnect can fix: QR expired (408), network drop (428),
// restart after the scan (515), upstream briefly down (502, 503, 504). Any other
// close (405 refused build, 403, 411, 500 ...) repeats on every retry, so pairing
// must stop with the code instead of looping with no QR.
const PAIR_RETRYABLE_CLOSES = new Set([408, 428, 502, 503, 504, 515]);

/** Error text for a pair-only close no reconnect can fix, or null when a reconnect may. */
export function pairCloseFailure(reason, message = '') {
  if (PAIR_RETRYABLE_CLOSES.has(reason)) return null;
  const detail = `${reason ?? 'no status'} ${message || ''}`.replace(/\s+/g, ' ').trim();
  return `WhatsApp closed the connection before linking (${detail}). `
    + 'Run pairing again; if it repeats, run `hermes update` (WhatsApp may have refused this WhatsApp Web version).';
}

const WA_VERSION_KEY = 'whatsapp.web_version';
// The login encoder writes each part as uint32: a larger number wraps on the wire.
const WA_VERSION_PART_MAX = 2 ** 32 - 1;

/**
 * The operator's WhatsApp Web version pin (config.yaml `whatsapp.web_version`, handed over as
 * WHATSAPP_WEB_VERSION): `[major, minor, revision]`, or null when unset. A malformed value throws
 * with the fix in its text: connecting with a guessed version would only loop on 405.
 */
export function parseWaVersionOverride(raw) {
  const text = String(raw ?? '').trim();
  if (!text) return null;
  if (!/^[0-9]+\.[0-9]+\.[0-9]+$/.test(text) || text.split('.').some(part => Number(part) > WA_VERSION_PART_MAX)) {
    throw new Error(`${WA_VERSION_KEY} must be three dot-separated numbers such as 2.3000.1023456789; `
      + `got "${text}". Fix it, or remove it to use automatic version resolution.`);
  }
  return text.split('.').map(Number);
}

/**
 * `{ version, source }` for the next connect: the pin when one is set (it skips the lookups, so it
 * keeps working while every version host is down), else the lookup's answer, else `fallback` (the
 * build bundled with Baileys, the one WhatsApp is most likely to refuse). `source` says which, and
 * whether a lookup answer is fresh or the last one seen while every source is failing.
 */
export function createVersionSelector({ override = null, fetchers = [], fallback = null, ...resolverOptions }) {
  let lookup = 'none';
  const resolve = createVersionResolver(fetchers, { ...resolverOptions, onResult: kind => { lookup = kind; } });
  return async function selectVersion() {
    if (override) return { version: override, source: `${WA_VERSION_KEY} in config.yaml` };
    const version = await resolve();
    if (version) {
      return { version, source: lookup === 'cached' ? 'last automatic lookup; version sources unreachable' : 'automatic lookup' };
    }
    return { version: fallback, source: 'Baileys built-in default; version sources unreachable' };
  };
}

/**
 * Reconnect delay after a close, plus whether to name the remedy. A 405 (WhatsApp refused the
 * WhatsApp Web build) repeats on every immediate retry, so consecutive 405s back off exponentially
 * up to `maxMs` instead of reconnecting every 3s forever; any other close or an open connection
 * resets the streak. A 405 is never a logout: the session stays on disk.
 */
export function createCloseBackoff({ baseMs = 3000, maxMs = 300000, hintAfter = 3 } = {}) {
  let refused = 0;
  return {
    onOpen() { refused = 0; },
    onClose(reason) {
      if (reason !== 405) {
        refused = 0;
        return { delayMs: reason === 515 ? 1000 : baseMs, refused, hint: false };
      }
      refused += 1;
      return { delayMs: Math.min(baseMs * 2 ** (refused - 1), maxMs), refused, hint: refused >= hintAfter };
    },
  };
}

/**
 * Version resolution guard. Asks every source at once and connects with the
 * newest build any of them reports.
 *
 * One source is not enough: fetchLatestBaileysVersion() reads a JSON file in
 * the Baileys GitHub repo that is only bumped when someone commits it, and it
 * answers `isLatest: true` whether or not WhatsApp still accepts that build.
 * When WhatsApp raises its minimum, every connect closes with 405 while that
 * fetch keeps "succeeding". fetchLatestWaWebVersion() reads web.whatsapp.com
 * itself, so taking the highest answer follows WhatsApp without a pin.
 *
 * Each fetch is bounded: they are plain fetches with no AbortSignal, and a
 * stalled one used to wedge the reconnect path (the scheduler above cannot
 * retry past an await that never settles). An answer with `isLatest: false`
 * is the build bundled in the library, which is what the fetchers return on
 * failure, so it is ignored. The newest version seen so far is cached and
 * reused when no source answers; before any success the resolver returns
 * null and callers fall back to the Baileys default.
 */
export function createVersionResolver(fetchVersionFns, {
  timeoutMs = 15000,
  log = console.log,
  onResult = () => {}, // 'fresh' | 'cached' | 'none': where this call's answer came from
} = {}) {
  const fetchers = Array.isArray(fetchVersionFns) ? fetchVersionFns : [fetchVersionFns];
  let cachedVersion = null;

  const bounded = async (fetchVersionFn) => {
    let timer = null;
    try {
      return await Promise.race([
        fetchVersionFn(),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error('version fetch timed out')), timeoutMs);
        }),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  };

  return async function resolveVersion() {
    const results = await Promise.allSettled(fetchers.map(bounded));
    const answers = [];
    const failures = [];
    for (const result of results) {
      if (result.status === 'rejected') {
        failures.push(result.reason?.message || String(result.reason));
      } else if (!Array.isArray(result.value?.version) || result.value.isLatest === false) {
        failures.push(result.value?.error?.message || 'stale or missing version');
      } else {
        answers.push(result.value.version);
      }
    }

    if (answers.length === 0) {
      log(`⚠️  WhatsApp Web version fetch failed (${failures.join('; ')}); using ${cachedVersion ? 'cached version' : 'library default'}.`);
      onResult(cachedVersion ? 'cached' : 'none');
      return cachedVersion;
    }

    const newest = answers.reduce((best, v) => (compareWaVersions(v, best) > 0 ? v : best));
    if (!cachedVersion || compareWaVersions(newest, cachedVersion) > 0) {
      if (answers.length > 1 && answers.some(v => compareWaVersions(v, newest) !== 0)) {
        log(`ℹ️  WhatsApp Web version sources disagree (${answers.map(v => v.join('.')).join(', ')}); using ${newest.join('.')}.`);
      }
      cachedVersion = newest;
    }
    onResult('fresh');
    return cachedVersion;
  };
}

// ── Pairing by code (Moe slice E3) ─────────────────────────────────────────
//
// A linked device can be authorised two ways: the phone scans a QR the new
// device shows, or the person types an 8-character code the new device asked
// WhatsApp for (Linked Devices › Link with phone number). A machine in the
// cloud has no screen for a QR that a phone could scan, so it takes the
// second road: `bridge.js --pair-only --pair-json --phone <number>` asks for a
// code and emits `{"event":"pairing_code","code":…}` instead of a QR.
//
// Both functions are pure so they can be tested without starting Baileys —
// the rule at the top of every *.test.mjs beside this file.

/** The number Baileys wants: digits with the country code, no `+`, no
 *  spaces, brackets or dashes. Null when what was given cannot be one
 *  (E.164 is 6 to 15 digits), so a caller refuses before opening a socket. */
export function normalizePairingPhone(raw) {
  if (raw === undefined || raw === null) return null;
  const digits = String(raw).replace(/[^0-9]/g, '');
  if (digits.length < 6 || digits.length > 15) return null;
  return digits;
}

/** What to do with one `connection.update` in pairing-by-code mode.
 *
 *  - no phone: the QR path, untouched ('qr');
 *  - already registered: this socket is a device, nothing to ask ('none');
 *  - asked already: Baileys hands out one code per registration, and the
 *    update that carries `qr` repeats every ~20 s ('none');
 *  - the first update carrying `qr`: the socket is open enough to send the
 *    registration iq, so ask now ('request'). `connecting` alone is not
 *    enough — `sendNode` throws before the socket is up — which is why the
 *    QR's arrival is the trigger rather than the connection state. */
export function pairingCodeDecision({ phone, registered, requested, qr }) {
  if (!phone) return 'qr';
  if (registered) return 'none';
  if (requested) return 'none';
  if (qr) return 'request';
  return 'wait';
}

/**
 * The name the phone lists this link under (WhatsApp > Linked Devices).
 * Baileys sends it as the first element of the `browser` triple; it used to
 * be the literal 'Hermes Agent', so every product built on this bridge
 * appeared on the person's phone under the engine's name. WHATSAPP_DEVICE_NAME
 * overrides it; unset, empty or whitespace keeps the default, so an existing
 * deployment is unchanged. Trimmed and capped: the phone shows a short label.
 */
export const DEFAULT_DEVICE_NAME = 'Hermes Agent';
export const MAX_DEVICE_NAME_LENGTH = 64;

export function resolveDeviceName(env = process.env) {
  const raw = env && typeof env.WHATSAPP_DEVICE_NAME === 'string'
    ? env.WHATSAPP_DEVICE_NAME.trim()
    : '';
  return raw ? raw.slice(0, MAX_DEVICE_NAME_LENGTH) : DEFAULT_DEVICE_NAME;
}

/**
 * Whether WHATSAPP_SYNC_FULL_HISTORY asks for the phone's whole history.
 */
export function fullHistoryRequested(env = process.env) {
  const v = env && env.WHATSAPP_SYNC_FULL_HISTORY;
  return typeof v === 'string' && ['1', 'true', 'yes', 'on'].includes(v.trim().toLowerCase());
}

/**
 * The browser triple. The first slot is the name the phone shows; the second
 * is the kind of device Baileys registers at pairing
 * (validate-connection.js generateRegistrationNode: platformType from
 * browser[1], 'Chrome' → CHROME, 'Desktop' → DESKTOP). Baileys' own recipe
 * for full history is syncFullHistory plus a 'Desktop' second slot (README
 * "Receive Full History": Browsers.macOS('Desktop')): the phone sends a web
 * browser companion a recent slice and a desktop app more. So with full
 * history on, the second slot is 'Desktop'. The first slot is never touched
 * — the phone still lists the link as WHATSAPP_DEVICE_NAME ("Moe") — and it
 * is why webSubPlatform stays WEB_BROWSER (getWebInfo only switches for
 * 'Mac OS'/'Windows' there). platformType is sent only in the registration
 * node, at pairing, so a link that already exists is not changed by this.
 */
export function browserDescription(env = process.env) {
  return [resolveDeviceName(env), fullHistoryRequested(env) ? 'Desktop' : 'Chrome', '120.0'];
}

/**
 * The history half of the makeWASocket settings.
 *
 * syncFullHistory alone is not enough. Baileys' default
 * shouldSyncHistoryMessage (Defaults/index.js) is
 * `({ syncType }) => syncType !== FULL`: it asks the phone for everything
 * (requireFullSync at pairing) and then drops every FULL chunk before
 * messaging-history.set, so nothing older than the recent slice ever
 * reached the store. With full history on, every history notification is
 * processed; with it off the key is left out and Baileys' default stands.
 * The signature is (msg: proto.Message.IHistorySyncNotification) => boolean.
 */
export function historySocketOptions(syncFullHistory) {
  if (!syncFullHistory) return { syncFullHistory: false };
  return { syncFullHistory: true, shouldSyncHistoryMessage: () => true };
}

/**
 * Throw away the Baileys auth state after the phone has unlinked this device.
 *
 * `--session` is handed straight to `useMultiFileAuthState`, so the directory
 * IS the auth folder: `creds.json` plus one file per key (`pre-key-*`,
 * `session-*`, `app-state-sync-key-*`, `sender-key-*`, `lid-mapping-*`).
 * After a 401 every one of them is dead — WhatsApp revoked the link, and no
 * amount of reconnecting brings it back.
 *
 * Leaving them behind is what turns one logout into a loop. The gateway's
 * preflight (`plugins/platforms/whatsapp/adapter.py`) decides "is this paired?"
 * by asking whether `creds.json` exists, so a revoked session still reads as
 * paired: the bridge starts, is logged out again, exits 1, and the adapter
 * reports `whatsapp_bridge_exited` with `retryable=True` and starts it again.
 * The person is shown "bridge process exited unexpectedly (code 1)", which
 * names neither the cause nor the cure, and the only way out is deleting
 * files by hand. Clearing the state makes the next preflight say the true
 * thing instead — "enabled but not paired" — which is the message that tells
 * them to pair again.
 *
 * Deletes by extension rather than by a list of key prefixes: Baileys names
 * key files after its own key types, and a version that adds one would walk
 * straight past a list. Anything that is not a `.json` is left alone, and so
 * is every sibling of the session directory — notably the message store,
 * which lives at `whatsapp/store/`, not inside `whatsapp/session/`.
 *
 * Returns the names removed, for the caller's log line. Never throws: this
 * runs on the way out of a process that is exiting anyway, and a failure to
 * tidy up must not replace the logout message with a stack trace.
 */
export function clearAuthState(sessionDir, fsImpl) {
  const fs = fsImpl || { readdirSync, unlinkSync };
  const removed = [];
  let entries;
  try {
    entries = fs.readdirSync(sessionDir);
  } catch {
    return removed;
  }
  for (const name of entries) {
    if (!name.endsWith('.json')) continue;
    try {
      fs.unlinkSync(path.join(sessionDir, name));
      removed.push(name);
    } catch {
      // Already gone, or not ours to delete. Keep going: a partial clear
      // still removes creds.json in the common case, which is what the
      // preflight reads.
    }
  }
  return removed;
}

const pad = (value, width = 2) => String(value).padStart(width, '0');

/** `2026-09-28 13:18:46,062` in local time: the asctime shape every file in logs/ uses. */
export function formatLogStamp(date) {
  const day = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
  const time = `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  return `${day} ${time},${pad(date.getMilliseconds(), 3)}`;
}

/**
 * libsignal (inside Baileys) logs whole session objects on open/close/remove, and
 * util.format prints their private, root and base keys. Keep the label only (#149860).
 */
function withoutSignalSessions(args) {
  return args.map(arg => (arg?.constructor?.name === 'SessionEntry' ? '<SessionEntry>' : arg));
}

/**
 * Stamp every console.log/info/warn/error line. The adapter captures stdout/stderr
 * verbatim into bridge.log, which otherwise cannot be sequenced (#97021).
 */
export function installConsoleStamps(target = console) {
  for (const method of ['log', 'info', 'warn', 'error']) {
    const original = target[method].bind(target);
    target[method] = (...args) => {
      const text = format(...withoutSignalSessions(args));
      original('%s', text ? `${formatLogStamp(new Date())} ${text}` : text);
    };
  }
}

/** Machine-read JSON event lines bypass the console stamp so line parsers see bare JSON. */
export function writeJsonLine(payload, stream = process.stdout) {
  stream.write(`${JSON.stringify(payload)}\n`);
}
