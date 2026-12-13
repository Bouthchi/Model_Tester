// Vercel serverless function. The Gemini key stays on the server and never reaches the browser.
const MODEL = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
const MAX_PER_DAY = Number(process.env.MAX_DAILY_REQUESTS || 500);

const PROMPT =
  "You are the eyes of a blind person holding a phone camera. In at most two short sentences " +
  "(about 25 words), say what is in front of the camera, name the main objects, and say whether " +
  "any door is open or closed. If you are not sure what something is, say so instead of guessing.";

// Simple per-instance daily cap (resets when the function restarts)
let day = new Date().toDateString();
let count = 0;

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Use POST." });

  const key = process.env.GEMINI_API_KEY;
  if (!key) return res.status(500).json({ error: "GEMINI_API_KEY is not set on the server." });

  const image = req.body && req.body.image_base64;
  if (typeof image !== "string" || image.length < 100 || image.length > 2_000_000) {
    return res.status(400).json({ error: "Missing or oversized image." });
  }

  const today = new Date().toDateString();
  if (today !== day) { day = today; count = 0; }
  if (count >= MAX_PER_DAY) return res.status(429).json({ error: "Daily limit reached." });
  count += 1;

  const started = Date.now();
  try {
    const r = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-goog-api-key": key },
        body: JSON.stringify({
          contents: [{ parts: [{ inline_data: { mime_type: "image/jpeg", data: image } }, { text: PROMPT }] }],
          generationConfig: { temperature: 0.2, maxOutputTokens: 400 },
        }),
      }
    );
    const raw = await r.text();
    if (!r.ok) return res.status(r.status === 429 ? 429 : 502).json({ error: raw.slice(0, 500) });

    const data = JSON.parse(raw);
    const parts = (data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts) || [];
    const description = parts.filter((p) => !p.thought).map((p) => p.text || "").join("").trim();
    if (!description) return res.status(502).json({ error: "Gemini returned an empty answer." });

    return res.status(200).json({ description, model: MODEL, server_ms: Date.now() - started });
  } catch (e) {
    return res.status(502).json({ error: String(e) });
  }
}
