export default {
  // ---------- scheduled handler (runs every day at 09:00 UTC) ----------
  async scheduled(event, env, ctx) {
    const NOW = Date.now();

    // 1️⃣  Remember the last run – stored as a tiny R2 object "last_ts"
    let lastTs = Number(
      await env.R2.get(`${env.R2_BUCKET}/last_ts`, { type: "json" }) ?? NOW
    );

    // 2️⃣  List every PNG object in the bucket
    const listing = await env.R2.list({
      bucket: env.R2_BUCKET,
      prefix: "",
      maxKeys: 1000,
    });

    const pngs = listing.objects.filter(o => o.key && o.key.endsWith(".png"));

    // 3️⃣  Keep only those newer than lastTs
    const freshly = pngs.filter(o => o.lastModified.getTime() > lastTs);
    if (freshly.length === 0) {
      // nothing new – just update the timestamp so the next run is a no‑op
      await env.R2.put(`${env.R2_BUCKET}/last_ts`, String(NOW), { expiration: "never" });
      return;
    }

    // 4️⃣  Build the caption with bold IST timestamp
    const ist = freshly[0].lastModified.toLocaleString("en-IN", {
      timeZone: "Asia/Kolkata",
      weekday: "short",
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
    const caption = `*GENERATED ${ist}* \n*${freshly[0].key}*`;

    // 5️⃣  Post the first new PNG to Telegram (you can loop over all if desired)
    const form = new FormData();
    form.append(
      "photo",
      await (await fetch(`https://${env.R2_BUCKET}.r2.cloudflarestorage.com/${freshly[0].key}`)).blob(),
      "image.png"
    );
    form.append("caption", caption);
    form.append("parse_mode", "Markdown");

    await fetch(
      `https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/sendPhoto`,
      { method: "POST", body: form }
    );

    // 6️⃣  Remember the newest timestamp we just processed
    const newest = freshly[0].lastModified.getTime();
    await env.R2.put(`${env.R2_BUCKET}/last_ts`, String(newest), { expiration: "never" });
  },

  // ---------- optional: minimal fallback fetch handler ----------
  async fetch(request, env, ctx) {
    return new Response("Hello world");
  },
};