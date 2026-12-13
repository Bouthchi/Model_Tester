# iGuide Model Tester

One page, one camera, three buttons. Switch between COCO-SSD, MobileNet and Gemini to compare
what each one sees. Speed numbers are measured automatically; a Right / Wrong tally gives a
quick informal accuracy count. A QR button shows a code that opens the same page on a phone.

## Deploy (Vercel)

1. Put this folder in a GitHub repository (a new one, or a folder inside the iGuide repo).
2. Vercel -> Add New -> Project -> import it.
   - If it is a folder inside another repo, set Root Directory to that folder.
   - Framework preset: Vite (detected automatically).
3. Settings -> Environment Variables:
   - `GEMINI_API_KEY` = the key from the Google AI Studio project that has NO billing attached
     (the same one that passed /test-gemini on Render).
   - Optional: `GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `MAX_DAILY_REQUESTS` (default 500).
4. Deploy. If Vercel asks visitors to log in, turn off Deployment Protection in Settings.
5. Open the site, tap QR, and show the code to your professor.

## Run locally

    npm install
    npm run dev

COCO-SSD and MobileNet work locally. The Gemini button needs the serverless function, so use the
deployed site, or run `npx vercel dev` with GEMINI_API_KEY in a `.env.local` file.

## Notes for your paper

- Load time, ms per frame and ms per Gemini answer are measured on the device and network you use.
  Write down which phone and network you tested on.
- Right / Wrong is a quick personal judgement of each result. It is informal. For the paper, also
  run the fixed test-scene protocol (same scenes, hand-labelled) described in the development log.
- COCO-SSD uses the library's default score threshold (0.5). MobileNet shows its top 3 answers.
