// One voice consultation over WebRTC: connects to the bot, builds the live
// transcript from RTVI events and keeps the fact map up to date.

import { useCallback, useEffect, useRef, useState } from "react";
import {
  PipecatClient,
  type BotOutputData,
  type UserInputData,
} from "@pipecat-ai/client-js";
import { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";
import type { Fact, FactsMessage, OrderedTest, OrdersMessage, SafeguardFlag } from "./api";

export type Status = "connecting" | "ready" | "ended" | "error";

export type Message = {
  id: number;
  role: "doctor" | "patient";
  text: string;
  /** Facts this patient reply revealed. */
  revealed: Fact[];
  /** Safeguarding warning on this doctor line, if it was flagged. */
  flag?: SafeguardFlag;
};

export type FactMap = { total: number; unlocked: Fact[]; newIds: string[] };

// Bot output that isn't the patient's words.
const SKIPPED_OUTPUT = new Set(["backchannel", "expression_sound", "expression_pause"]);

export function useConsultation(conversationId: string, voice: boolean) {
  const [status, setStatus] = useState<Status>("connecting");
  const [error, setError] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [interim, setInterim] = useState("");
  const [facts, setFacts] = useState<FactMap>({ total: 0, unlocked: [], newIds: [] });
  const [micOn, setMicOn] = useState(voice);
  const [doctorSpeaking, setDoctorSpeaking] = useState(false);
  const [patientSpeaking, setPatientSpeaking] = useState(false);
  const [orders, setOrders] = useState<OrderedTest[]>([]);

  const clientRef = useRef<PipecatClient | null>(null);
  const nextId = useRef(1);
  // The patient reply being spoken: its text per TTS segment, so words that
  // arrive one by one replace the segment's text instead of repeating it.
  const openReply = useRef<{ id: number; segments: Map<number, string> } | null>(null);

  useEffect(() => {
    let cancelled = false;
    const audio = new Audio();
    audio.autoplay = true;

    const addDoctorLine = (text: string) => {
      openReply.current = null;
      const id = nextId.current++;
      setMessages((m) => [...m, { id, role: "doctor", text, revealed: [] }]);
    };

    const onBotOutput = (data: BotOutputData) => {
      if (data.output_type && SKIPPED_OUTPUT.has(data.output_type)) return;
      // Spoken text appears as it is spoken, so an interruption cuts it where the
      // patient stopped. Text that won't be spoken comes whole.
      const text = data.spoken_progress
        ? data.spoken_progress.accumulated_text
        : data.will_be_spoken
          ? ""
          : data.text;
      if (!text.trim()) return;
      let reply = openReply.current;
      if (!reply) {
        reply = { id: nextId.current++, segments: new Map() };
        openReply.current = reply;
        const id = reply.id;
        setMessages((m) => [...m, { id, role: "patient", text: "", revealed: [] }]);
      }
      reply.segments.set(data.segment_id ?? reply.segments.size, text);
      const full = [...reply.segments.entries()]
        .sort(([a], [b]) => a - b)
        .map(([, t]) => t.trim())
        .join(" ");
      const id = reply.id;
      setMessages((m) => m.map((msg) => (msg.id === id ? { ...msg, text: full } : msg)));
    };

    const onUserInput = (data: UserInputData) => {
      if (data.input_type === "backchannel") return;
      if (!data.final) {
        setInterim(data.text);
        return;
      }
      setInterim("");
      if (data.text.trim()) addDoctorLine(data.text.trim());
    };

    // The flag arrives a moment after the doctor's line; attach it to that line
    // (the latest one its question contains), or else to the latest doctor line.
    const onSafeguardFlag = (flag: SafeguardFlag) => {
      const question = flag.question.trim().toLowerCase();
      setMessages((m) => {
        const doctor = m.filter((x) => x.role === "doctor" && !x.flag);
        const target =
          [...doctor].reverse().find((x) => x.text && question.includes(x.text.trim().toLowerCase())) ??
          doctor[doctor.length - 1];
        if (!target) return m;
        return m.map((x) => (x.id === target.id ? { ...x, flag } : x));
      });
    };

    const onServerMessage = (data: unknown) => {
      const msg = data as FactsMessage | SafeguardFlag | OrdersMessage | null;
      if (msg?.type === "orders") {
        setOrders(msg.orders); // tests ordered before a resume
        return;
      }
      if (msg?.type === "safeguard_flag") {
        onSafeguardFlag(msg);
        return;
      }
      if (msg?.type !== "facts") return;
      setFacts({ total: msg.total, unlocked: msg.unlocked, newIds: msg.new });
      if (!msg.new.length) return;
      const revealed = msg.unlocked.filter((f) => msg.new.includes(f.id));
      setMessages((m) => {
        const last = [...m].reverse().find((x) => x.role === "patient");
        if (!last) return m;
        return m.map((x) =>
          x.id === last.id ? { ...x, revealed: [...x.revealed, ...revealed] } : x,
        );
      });
    };

    const client = new PipecatClient({
      transport: new SmallWebRTCTransport(),
      enableMic: voice,
      enableCam: false,
      callbacks: {
        onBotReady: () => !cancelled && setStatus("ready"),
        onDisconnected: () =>
          !cancelled && setStatus((s) => (s === "error" ? s : "ended")),
        onError: (message) => {
          if (cancelled) return;
          const detail = (message.data as { message?: string } | undefined)?.message;
          setError(detail ?? "The connection to the patient failed.");
          setStatus("error");
        },
        onTrackStarted: (track, participant) => {
          // The SmallWebRTC transport reports the bot's track without a participant;
          // only our own mic comes with `local: true`.
          if (track.kind === "audio" && !participant?.local) {
            audio.srcObject = new MediaStream([track]);
          }
        },
        onUserInput,
        onBotOutput,
        onServerMessage,
        onUserStartedSpeaking: () => setDoctorSpeaking(true),
        onUserStoppedSpeaking: () => setDoctorSpeaking(false),
        onBotStartedSpeaking: () => setPatientSpeaking(true),
        onBotStoppedSpeaking: () => setPatientSpeaking(false),
      },
    });
    clientRef.current = client;

    client
      .startBotAndConnect({
        endpoint: "/start",
        requestData: { transport: "webrtc", body: { conversation_id: conversationId } },
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : "Could not reach the patient.");
        setStatus("error");
      });

    return () => {
      cancelled = true;
      clientRef.current = null;
      void client.disconnect();
      audio.srcObject = null;
    };
  }, [conversationId, voice]);

  const sendText = useCallback(async (text: string) => {
    const client = clientRef.current;
    if (!client || !text.trim()) return;
    // The bot echoes the line back as user input, which adds it to the transcript.
    await client.sendText(text.trim());
  }, []);

  /** Order a test by id, name or alias; resolves with its result, rejects if unavailable. */
  const orderTest = useCallback(async (test: string) => {
    const client = clientRef.current;
    if (!client) throw new Error("Not connected to the patient.");
    try {
      const result = (await client.sendClientRequest("order_test", { test })) as OrderedTest;
      setOrders((o) => [...o, result]);
      return result;
    } catch (e) {
      // The bot answers an unknown test with an error response carrying its message.
      const detail =
        (e as { data?: { error?: string } } | undefined)?.data?.error ??
        (e instanceof Error ? e.message : null);
      throw new Error(detail ?? `${test} is not available in this case.`);
    }
  }, []);

  const toggleMic = useCallback(() => {
    const client = clientRef.current;
    if (!client) return;
    const next = !client.isMicEnabled;
    client.enableMic(next);
    setMicOn(next);
  }, []);

  const end = useCallback(async () => {
    await clientRef.current?.disconnect();
  }, []);

  return {
    status,
    error,
    messages,
    interim,
    facts,
    micOn,
    doctorSpeaking,
    patientSpeaking,
    orders,
    orderTest,
    sendText,
    toggleMic,
    end,
  };
}
