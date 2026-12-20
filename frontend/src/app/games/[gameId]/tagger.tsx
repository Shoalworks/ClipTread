"use client";

import Link from "next/link";
import {
  type ChangeEvent,
  type FormEvent,
  useCallback,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import {
  EVENT_TYPES,
  type EventType,
  type GameEvent,
  type Team,
  createEvent,
  deleteEvent,
  listEvents,
} from "@/lib/events";
import { checkDriveVideo, driveStreamUrl, parseDriveId } from "@/lib/drive";
import { parseYouTubeId } from "@/lib/youtube";
import { AnswerKeyExport } from "./answer-key-export";
import { EventList } from "./event-list";
import { FilePlayer } from "./file-player";
import { EVENT_KEYS, EVENT_LABELS, describeEvent, formatTime } from "./format";
import type { PlayerHandle, VideoSource } from "./player";
import styles from "./tagger.module.css";
import { YouTubePlayer } from "./youtube-player";

const KEY_TO_EVENT: Record<string, EventType> = { s: "shot", g: "goal", e: "exclusion", c: "counterattack", t: "turnover" };
const SEEK_BEFORE_EVENT_S = 2;

// The video link for each game is remembered in this browser, so reopening the game reloads it.
const linkKey = (gameId: string) => `cliptread:link:${gameId}`;

const DRIVE_LOAD_ERROR =
  "Could not play this Google Drive video. It may not be an .mp4 or .webm the browser can play, " +
  "or Google stopped serving it. Download it and use Choose File instead.";

/** Turn a pasted YouTube or Google Drive link into a video source. Null if it is neither. */
function parseVideoLink(text: string): VideoSource | null {
  const videoId = parseYouTubeId(text);
  if (videoId) return { kind: "youtube", videoId };
  const fileId = parseDriveId(text);
  if (fileId) return { kind: "drive", fileId };
  return null;
}

function subscribeToStorage(onChange: () => void): () => void {
  window.addEventListener("storage", onChange);
  return () => window.removeEventListener("storage", onChange);
}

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
  const playerRef = useRef<PlayerHandle | null>(null);
  const [pickedSource, setSource] = useState<VideoSource | null>(null);
  // Until the user picks a video, fall back to the video link last used for this game.
  const savedLink = useSyncExternalStore(
    subscribeToStorage,
    () => window.localStorage.getItem(linkKey(gameId)),
    () => null,
  );
  const source: VideoSource | null = pickedSource ?? (savedLink ? parseVideoLink(savedLink) : null);
  const [linkText, setLinkText] = useState("");
  // Result of asking the backend whether Drive will serve the current Drive file.
  const [driveCheck, setDriveCheck] = useState<{ fileId: string; error: string | null } | null>(
    null,
  );
  const driveFileId = source?.kind === "drive" ? source.fileId : null;
  const driveReady = driveFileId !== null && driveCheck?.fileId === driveFileId;
  const driveError = driveReady ? driveCheck.error : null;

  // Check a Drive file before showing the player, so a refusal (quota, not shared) shows a
  // clear message instead of a player that spins forever.
  useEffect(() => {
    if (!driveFileId) return;
    let cancelled = false;
    void checkDriveVideo(driveFileId).then((error) => {
      if (!cancelled) setDriveCheck({ fileId: driveFileId, error });
    });
    return () => {
      cancelled = true;
    };
  }, [driveFileId]);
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

  // Revoke a file's object URL when the video changes or the page unmounts.
  useEffect(() => {
    if (pickedSource?.kind !== "file") return;
    return () => URL.revokeObjectURL(pickedSource.url);
  }, [pickedSource]);

  // Clicking the YouTube embed moves keyboard focus into its iframe, where our shortcuts
  // can't hear keys. Take focus back right away so tagging keeps working.
  useEffect(() => {
    const onBlur = () => {
      window.setTimeout(() => {
        const active = document.activeElement;
        if (active instanceof HTMLIFrameElement) {
          active.blur();
          window.focus();
        }
      }, 0);
    };
    window.addEventListener("blur", onBlur);
    return () => window.removeEventListener("blur", onBlur);
  }, []);

  // Stable callbacks: the players re-create themselves when these change.
  const handlePlayerReady = useCallback((player: PlayerHandle | null) => {
    playerRef.current = player;
  }, []);
  const handlePlayerError = useCallback((message: string) => setError(message), []);
  // The Drive video failed to load: replace the player with the error, and ask the backend for
  // Drive's reason (quota exceeded, not shared).
  const handleDriveLoadError = useCallback(
    (message: string) => {
      if (!driveFileId) return;
      const fileId = driveFileId;
      setDriveCheck({ fileId, error: message });
      void checkDriveVideo(fileId).then((reason) => {
        if (reason) setDriveCheck({ fileId, error: reason });
      });
    },
    [driveFileId],
  );

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setSource({ kind: "file", url: URL.createObjectURL(file), name: file.name });
    setCurrentTime(0);
    setError("");
    setStatus(`Loaded ${file.name}`);
    // Return focus to the page so shortcuts work right away.
    e.target.blur();
  }

  function handleLinkSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const linked = parseVideoLink(linkText);
    if (!linked) {
      setError("That doesn't look like a YouTube or Google Drive video link.");
      return;
    }
    window.localStorage.setItem(linkKey(gameId), linkText.trim());
    setSource(linked);
    setCurrentTime(0);
    setError("");
    setStatus(linked.kind === "youtube" ? "Loaded YouTube video" : "Loading Google Drive video…");
    // Leave the text field so shortcuts work right away.
    (document.activeElement as HTMLElement | null)?.blur();
  }

  async function tag(type: EventType) {
    const video = playerRef.current;
    if (!video) {
      setError("Load a video first.");
      return;
    }
    const parsed = parseCap(capText);
    if (!parsed.ok) {
      setError("Cap number must be 1-99, or empty for unknown.");
      return;
    }
    const time = Math.round(video.currentTime() * 10) / 10;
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
    const video = playerRef.current;
    if (!video) return;
    const duration = video.duration();
    const max = Number.isFinite(duration) ? duration : Infinity;
    const target = Math.min(max, Math.max(0, seconds));
    video.seek(target);
    setCurrentTime(target);
  }

  function seekBy(delta: number) {
    const video = playerRef.current;
    if (video) seekTo(video.currentTime() + delta);
  }

  function togglePlay() {
    const video = playerRef.current;
    if (!video) return;
    if (video.paused()) video.play();
    else video.pause();
  }

  function jumpToEvent(event: GameEvent) {
    const video = playerRef.current;
    if (!video) {
      setError("Load a video first.");
      return;
    }
    seekTo(event.time_s - SEEK_BEFORE_EVENT_S);
    video.play();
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

  const hasVideo = source !== null;
  // Row nearest to the playhead, highlighted in the list.
  const activeId = useMemo(() => {
    if (!hasVideo || events.length === 0) return null;
    let best = events[0];
    for (const e of events) {
      if (Math.abs(e.time_s - currentTime) < Math.abs(best.time_s - currentTime)) best = e;
    }
    return best.id;
  }, [events, currentTime, hasVideo]);

  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <Link href="/">← All games</Link> ·{" "}
        <Link href={`/games/${encodeURIComponent(gameId)}/stats`}>Stats</Link>
        <h1>
          Game <code>{gameId}</code>
        </h1>
      </header>

      <div className={styles.layout}>
        <section className={styles.videoColumn}>
          <div className={styles.sources}>
            <label className={styles.filePicker}>
              Video file (stays on your computer, nothing is uploaded):{" "}
              <input type="file" accept="video/*" onChange={handleFileChange} />
            </label>
            <form className={styles.youtubeForm} onSubmit={handleLinkSubmit}>
              <label htmlFor="video-link">or a YouTube / Google Drive link:</label>
              <input
                id="video-link"
                type="text"
                inputMode="url"
                placeholder="https://drive.google.com/file/d/... or https://youtu.be/..."
                value={linkText}
                onChange={(e) => setLinkText(e.target.value)}
              />
              <button type="submit">Load</button>
            </form>
            <p className={styles.muted}>
              Game footage includes minors: use <strong>unlisted</strong> on YouTube, and
              &quot;Anyone with the link&quot; (not public on the web) on Google Drive. Private
              videos can&apos;t be played here.
            </p>
          </div>
          {source?.kind === "file" && (
            <FilePlayer
              url={source.url}
              onReady={handlePlayerReady}
              onTime={setCurrentTime}
              onError={handlePlayerError}
            />
          )}
          {source?.kind === "drive" && !driveReady && (
            <div className={styles.videoPlaceholder}>Checking the Google Drive video…</div>
          )}
          {source?.kind === "drive" && driveError && (
            <div className={`${styles.videoPlaceholder} ${styles.videoError}`} role="alert">
              {driveError}
            </div>
          )}
          {source?.kind === "drive" && driveReady && !driveError && (
            <FilePlayer
              url={driveStreamUrl(source.fileId)}
              onReady={handlePlayerReady}
              onTime={setCurrentTime}
              onError={handlePlayerError}
              onLoadError={handleDriveLoadError}
              loadErrorMessage={DRIVE_LOAD_ERROR}
            />
          )}
          {source?.kind === "youtube" && (
            <YouTubePlayer
              videoId={source.videoId}
              onReady={handlePlayerReady}
              onTime={setCurrentTime}
              onError={handlePlayerError}
            />
          )}
          {!source && (
            <div className={styles.videoPlaceholder}>
              Pick a local video file or paste a YouTube or Google Drive link to start tagging.
            </div>
          )}
          {source && (
            <p className={styles.muted}>
              {source.kind === "file"
                ? source.name
                : source.kind === "youtube"
                  ? `YouTube ${source.videoId}`
                  : `Google Drive ${source.fileId}`} ·{" "}
              {formatTime(currentTime)}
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
                <kbd>S</kbd> <kbd>G</kbd> <kbd>E</kbd> <kbd>C</kbd> <kbd>T</kbd>
              </dt>
              <dd>Shot, goal, exclusion, counterattack, turnover</dd>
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
      <AnswerKeyExport gameId={gameId} currentTime={source ? currentTime : null} />
    </main>
  );
}
