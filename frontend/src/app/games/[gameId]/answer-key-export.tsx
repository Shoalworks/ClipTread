"use client";

import { useState } from "react";
import { getAnswerKey } from "@/lib/events";
import { formatTime, parseTime } from "./format";
import styles from "./tagger.module.css";

interface AnswerKeyExportProps {
  gameId: string;
  /** Current video time in seconds, or null when no video is loaded. */
  currentTime: number | null;
}

/**
 * Download this game's tags as an answer key for scoring the AI: the human tags between
 * "Tagged from" and "to", in the format `python -m cliptread_ml score` reads.
 */
export function AnswerKeyExport({ gameId, currentTime }: AnswerKeyExportProps) {
  const [startText, setStartText] = useState("0:00");
  const [endText, setEndText] = useState("");
  const [description, setDescription] = useState("");
  const [message, setMessage] = useState("");

  async function download() {
    const start = parseTime(startText);
    const end = parseTime(endText);
    if (start === null || end === null || end <= start) {
      setMessage("Set the tagged range: start and end as m:ss, with the end after the start.");
      return;
    }
    try {
      const key = await getAnswerKey(gameId, start, end, description.trim());
      const blob = new Blob([JSON.stringify(key, null, 2) + "\n"], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${gameId}.labels.json`;
      link.click();
      URL.revokeObjectURL(url);
      setMessage(
        `Saved ${key.events.length} tags from ${formatTime(start)} to ${formatTime(end)} ` +
          `as ${gameId}.labels.json.`,
      );
    } catch (err) {
      setMessage(`Could not export: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  const setNow = (setter: (text: string) => void) => () => {
    if (currentTime !== null) setter(formatTime(currentTime));
  };

  return (
    <section className={styles.exportBox}>
      <h2>Export answer key</h2>
      <p className={styles.muted}>
        Save your tags as a file the AI can be scored against. Set the range you tagged
        completely: anything outside it is ignored, so untagged parts don&apos;t count against the
        AI.
      </p>
      <div className={styles.exportRow}>
        <label>
          Tagged from{" "}
          <input value={startText} onChange={(e) => setStartText(e.target.value)} size={8} />
        </label>
        <button type="button" onClick={setNow(setStartText)} disabled={currentTime === null}>
          Use current time
        </button>
        <label>
          to{" "}
          <input
            value={endText}
            placeholder="m:ss"
            onChange={(e) => setEndText(e.target.value)}
            size={8}
          />
        </label>
        <button type="button" onClick={setNow(setEndText)} disabled={currentTime === null}>
          Use current time
        </button>
      </div>
      <div className={styles.exportRow}>
        <label className={styles.grow}>
          Note{" "}
          <input
            value={description}
            placeholder="e.g. Q1 and Q2, tagged by Jonathan"
            onChange={(e) => setDescription(e.target.value)}
          />
        </label>
        <button type="button" className={styles.exportButton} onClick={() => void download()}>
          Download answer key
        </button>
      </div>
      {message && <p className={styles.status}>{message}</p>}
    </section>
  );
}
