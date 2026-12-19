"use client";

import Link from "next/link";
import { type ChangeEvent, useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import {
  EVENT_TYPES,
  type EventType,
  type GameEvent,
  type Team,
  createEvent,
  deleteEvent,
  listEvents,
} from "@/lib/events";
import { EventList } from "./event-list";
import { EVENT_KEYS, EVENT_LABELS, describeEvent, formatTime } from "./format";
import styles from "./tagger.module.css";

const KEY_TO_EVENT: Record<string, EventType> = { s: "shot", g: "goal", e: "exclusion", c: "counterattack" };
const SEEK_BEFORE_EVENT_S = 2;

function byTime(a: GameEvent, b: GameEvent): number {
  return a.time_s - b.time_s;
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** True when a key press is meant for a form field, not for the tagger. */
function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
}

/** Turn the cap field text into a cap number: "" -> null, "7" -> 7, "0"/"00" -> invalid. */
function parseCap(text: string): { ok: true; cap: number | null } | { ok: false } {
  if (text === "") return { ok: true, cap: null };
  const cap = Number(text);
  return Number.isInteger(cap) && cap >= 1 && cap <= 99 ? { ok: true, cap } : { ok: false };
}

export function Tagger({ gameId }: { gameId: string }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoName, setVideoName] = useState<string>("");
  const [currentTime, setCurrentTime] = useState(0);

  const [events, setEvents] = useState<GameEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [team, setTeam] = useState<Team>("home");
  const [capText, setCapText] = useState("");
  // Ids of events created in this session, newest last, for Z (undo).
  const [sessionIds, setSessionIds] = useState<string[]>([]);

  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    listEvents(gameId)
      .then((loaded) => {
        if (!cancelled) setEvents([...loaded].sort(byTime));
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(`Could not load events: ${errorText(err)}`);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [gameId]);

  // Revoke the object URL when the video changes or the page unmounts.
  useEffect(() => {
    if (!videoUrl) return;
    return () => URL.revokeObjectURL(videoUrl);
  }, [videoUrl]);

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setVideoUrl(URL.createObjectURL(file));
    setVideoName(file.name);
    setCurrentTime(0);
    setStatus(`Loaded ${file.name}`);
    // Return focus to the page so shortcuts work right away.
    e.target.blur();
  }

  async function tag(type: EventType) {
    const video = videoRef.current;
    if (!videoUrl || !video) {
      setError("Pick a video file first.");
      return;
    }
    const parsed = parseCap(capText);
    if (!parsed.ok) {
      setError("Cap number must be 1-99, or empty for unknown.");
      return;
    }
    const time = Math.round(video.currentTime * 10) / 10;
    setError("");
    try {
      const created = await createEvent(gameId, {
        type,
        time_s: time,
        team,
        cap_number: parsed.cap,
      });
      setEvents((prev) => [...prev, created].sort(byTime));
      setSessionIds((prev) => [...prev, created.id]);
      setStatus(describeEvent(type, team, parsed.cap, time));
    } catch (err) {
      setError(`Could not save ${EVENT_LABELS[type].toLowerCase()}: ${errorText(err)}`);
    }
  }

  async function remove(event: GameEvent, verb = "Deleted") {
    setError("");
    try {
      await deleteEvent(gameId, event.id);
      setEvents((prev) => prev.filter((e) => e.id !== event.id));
      setSessionIds((prev) => prev.filter((id) => id !== event.id));
      setStatus(`${verb}: ${describeEvent(event.type, event.team, event.cap_number, event.time_s)}`);
    } catch (err) {
      setError(`Could not delete event: ${errorText(err)}`);
    }
  }

  function undo() {
    const lastId = sessionIds.at(-1);
    const last = events.find((e) => e.id === lastId);
    if (!last) {
      setStatus("Nothing to undo.");
      return;
    }
    void remove(last, "Undone");
  }

  function seekTo(seconds: number) {
    const video = videoRef.current;
    if (!video) return;
    const max = Number.isFinite(video.duration) ? video.duration : Infinity;
    video.currentTime = Math.min(max, Math.max(0, seconds));
  }

  function seekBy(delta: number) {
    const video = videoRef.current;
    if (video) seekTo(video.currentTime + delta);
  }

  function togglePlay() {
    const video = videoRef.current;
    if (!video || !videoUrl) return;
    if (video.paused) video.play().catch(() => setError("Could not play the video."));
    else video.pause();
  }

  function jumpToEvent(event: GameEvent) {
    const video = videoRef.current;
    if (!video || !videoUrl) {
      setError("Pick a video file first.");
      return;
    }
    seekTo(event.time_s - SEEK_BEFORE_EVENT_S);
    video.play().catch(() => setError("Could not play the video."));
  }

  function typeCapDigit(digit: string) {
    // Two digits max: a third digit starts a new number.
    setCapText((prev) => (prev.length >= 2 ? digit : prev + digit));
  }

  const onKeyDown = useEffectEvent((e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (isTypingTarget(e.target)) return;
    const key = e.key.toLowerCase();

    if (key in KEY_TO_EVENT) {
      if (!e.repeat) void tag(KEY_TO_EVENT[key]);
    } else if (key === "h") setTeam("home");
    else if (key === "a") setTeam("away");
    else if (/^[0-9]$/.test(key)) typeCapDigit(key);
    else if (key === "backspace" || key === "n") setCapText("");
    else if (key === " ") togglePlay();
    else if (key === "arrowleft") seekBy(e.shiftKey ? -1 : -5);
    else if (key === "arrowright") seekBy(e.shiftKey ? 1 : 5);
    else if (key === "z") {
      if (!e.repeat) undo();
    } else return;

    // We handled the key: stop page scroll, button activation and native video shortcuts.
    e.preventDefault();
  });

  useEffect(() => {
    const listener = (e: KeyboardEvent) => onKeyDown(e);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  // Row nearest to the playhead, highlighted in the list.
  const activeId = useMemo(() => {
    if (!videoUrl || events.length === 0) return null;
    let best = events[0];
    for (const e of events) {
      if (Math.abs(e.time_s - currentTime) < Math.abs(best.time_s - currentTime)) best = e;
    }
    return best.id;
  }, [events, currentTime, videoUrl]);

  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <Link href="/">← All games</Link>
        <h1>
          Game <code>{gameId}</code>
        </h1>
      </header>

      <div className={styles.layout}>
        <section className={styles.videoColumn}>
          <label className={styles.filePicker}>
            Video file (stays on your computer, nothing is uploaded):{" "}
            <input type="file" accept="video/*" onChange={handleFileChange} />
          </label>
          {videoUrl ? (
            <video
              ref={videoRef}
              className={styles.video}
              src={videoUrl}
              controls
              onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
              onSeeked={(e) => setCurrentTime(e.currentTarget.currentTime)}
            />
          ) : (
            <div className={styles.videoPlaceholder}>Pick a local video file to start tagging.</div>
          )}
          {videoUrl && (
            <p className={styles.muted}>
              {videoName} · {formatTime(currentTime)}
            </p>
          )}

          <p className={styles.status} role="status" aria-live="polite">
            {status}
          </p>
          {error && (
            <p className={styles.error} role="alert">
              {error}
            </p>
          )}
        </section>

        <aside className={styles.panel}>
          <fieldset className={styles.group}>
            <legend>Team</legend>
            {(["home", "away"] as const).map((t) => (
              <button
                key={t}
                type="button"
                className={`${styles.teamButton} ${t === "home" ? styles.home : styles.away}`}
                aria-pressed={team === t}
                onClick={() => setTeam(t)}
              >
                {t === "home" ? "Home (H)" : "Away (A)"}
              </button>
            ))}
          </fieldset>

          <fieldset className={styles.group}>
            <legend>Cap number</legend>
            <input
              className={styles.capInput}
              type="text"
              inputMode="numeric"
              placeholder="?"
              aria-label="Cap number, empty for unknown"
              value={capText}
              maxLength={2}
              onChange={(e) => setCapText(e.target.value.replace(/\D/g, "").slice(0, 2))}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === "Escape") e.currentTarget.blur();
              }}
            />
            <button type="button" onClick={() => setCapText("")} disabled={capText === ""}>
              Clear (N)
            </button>
          </fieldset>

          <fieldset className={styles.group}>
            <legend>Tag at current time</legend>
            <div className={styles.eventButtons}>
              {EVENT_TYPES.map((type) => (
                <button
                  key={type}
                  type="button"
                  className={styles.eventButton}
                  onClick={() => void tag(type)}
                >
                  {EVENT_LABELS[type]} <kbd>{EVENT_KEYS[type]}</kbd>
                </button>
              ))}
            </div>
            <button type="button" onClick={undo} disabled={sessionIds.length === 0}>
              Undo last tag (Z)
            </button>
          </fieldset>

          <details className={styles.cheatSheet} open>
            <summary>Keyboard shortcuts</summary>
            <dl>
              <dt>
                <kbd>S</kbd> <kbd>G</kbd> <kbd>E</kbd> <kbd>C</kbd>
              </dt>
              <dd>Shot, goal, exclusion, counterattack</dd>
              <dt>
                <kbd>H</kbd> / <kbd>A</kbd>
              </dt>
              <dd>Team home / away</dd>
              <dt>
                <kbd>0</kbd>–<kbd>9</kbd>
              </dt>
              <dd>Type cap number (2 digits max)</dd>
              <dt>
                <kbd>Backspace</kbd> / <kbd>N</kbd>
              </dt>
              <dd>Clear cap (unknown)</dd>
              <dt>
                <kbd>Space</kbd>
              </dt>
              <dd>Play / pause</dd>
              <dt>
                <kbd>←</kbd> <kbd>→</kbd>
              </dt>
              <dd>Seek 5 s (with Shift: 1 s)</dd>
              <dt>
                <kbd>Z</kbd>
              </dt>
              <dd>Undo last tag</dd>
            </dl>
            <p className={styles.muted}>Shortcuts pause while you type in a field.</p>
          </details>
        </aside>
      </div>

      <section>
        <h2>Events {!loading && `(${events.length})`}</h2>
        {loading ? (
          <p className={styles.muted}>Loading events…</p>
        ) : (
          <EventList events={events} activeId={activeId} onSeek={jumpToEvent} onDelete={(e) => void remove(e)} />
        )}
      </section>
    </main>
  );
}
