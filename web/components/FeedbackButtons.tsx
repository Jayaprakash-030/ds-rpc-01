"use client";

import { FormEvent, useState } from "react";
import { errorMessage, sendFeedback } from "@/lib/api";

interface FeedbackButtonsProps {
  accessToken: string;
  feedbackToken: string;
}

/** Thumbs up and down under one answer, with an optional reason after a thumbs down. */
export function FeedbackButtons({
  accessToken,
  feedbackToken,
}: FeedbackButtonsProps) {
  const [helpful, setHelpful] = useState<boolean | null>(null);
  const [comment, setComment] = useState("");
  const [askWhy, setAskWhy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [note, setNote] = useState("");

  async function save(newHelpful: boolean, newComment = "") {
    setSaving(true);
    setNote("");
    try {
      await sendFeedback(accessToken, {
        feedback_token: feedbackToken,
        helpful: newHelpful,
        comment: newComment,
      });
      setHelpful(newHelpful);
      // The box opens after a thumbs down and closes once the reason is sent
      setAskWhy(!newHelpful && !newComment);
      setNote("Thanks for your feedback.");
    } catch (err) {
      setNote(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  function handleReason(event: FormEvent) {
    event.preventDefault();
    if (comment.trim()) void save(false, comment.trim());
  }

  return (
    <div className="feedback">
      <div className="feedback-row">
        <button
          type="button"
          className="btn-thumb"
          aria-label="Good answer"
          aria-pressed={helpful === true}
          disabled={saving || helpful === true}
          onClick={() => void save(true)}
        >
          👍
        </button>
        <button
          type="button"
          className="btn-thumb"
          aria-label="Bad answer"
          aria-pressed={helpful === false}
          disabled={saving || helpful === false}
          onClick={() => void save(false)}
        >
          👎
        </button>
        <span role="status">{note}</span>
      </div>

      {askWhy ? (
        <form className="feedback-row" onSubmit={handleReason}>
          <input
            aria-label="What was wrong with this answer?"
            placeholder="What was wrong? (optional)"
            maxLength={1000}
            value={comment}
            onChange={(e) => setComment(e.target.value)}
          />
          <button
            type="submit"
            className="btn-ghost btn-compact"
            disabled={saving || !comment.trim()}
          >
            Send
          </button>
        </form>
      ) : null}
    </div>
  );
}
