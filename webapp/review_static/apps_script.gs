// SafeCall review - Google Apps Script backend (paste into Extensions > Apps Script of a new
// Google Sheet, then Deploy > New deployment > Web app, Execute as: Me, Who has access: Anyone).
//
// GET  ?action=assign&name=..&lang=..&pool=400&per=100
//      -> {items:[ids], answered:{id:{pick,unsure,note}}}   (same name+lang = same items)
// POST body (text/plain JSON) {reviewer, display_name, lang, item, pick (correct|strength|wrong), unsure, note,
//      details: JSON string {sA, sB (5 rubric scores 1-5 each), covA, covB (0-100), errA, errB}}
//      -> {ok:true}; one row per answer in the "answers" sheet (a changed answer adds a row;
//         the latest row per reviewer+item counts).
// Items least handed out so far come first (random among ties), so the first reviewers of a
// language cover the whole pool and later reviewers add second opinions.

function sheet_(name, header) {
  const ss = SpreadsheetApp.getActive();
  let s = ss.getSheetByName(name);
  if (!s) { s = ss.insertSheet(name); s.appendRow(header); s.setFrozenRows(1); }
  return s;
}
function json_(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}
function clean_(x, n) { return String(x == null ? '' : x).slice(0, n); }

function doGet(e) {
  const p = e.parameter || {};
  if (p.action !== 'assign') return json_({ok: true});
  const name = clean_(p.name, 60).trim().toLowerCase(), lang = clean_(p.lang, 10);
  const pool = Math.min(2000, parseInt(p.pool, 10) || 400), per = Math.min(200, parseInt(p.per, 10) || 100);
  if (!name || !/^[a-z-]{2,5}$/.test(lang)) return json_({error: 'bad request'});
  const lock = LockService.getScriptLock();
  lock.waitLock(25000);
  try {
    const as = sheet_('assignments_v3', ['time', 'reviewer', 'lang', 'items']);
    const rows = as.getDataRange().getValues().slice(1);
    let mine = null;
    const count = {};
    rows.forEach(r => {
      if (r[2] !== lang) return;
      const ids = String(r[3]).split(',');
      if (String(r[1]) === name) mine = ids;
      ids.forEach(i => count[i] = (count[i] || 0) + 1);
    });
    if (!mine) {
      const ids = [];
      for (let i = 1; i <= pool; i++) ids.push(lang + '-' + ('00' + i).slice(-3));
      for (let i = ids.length - 1; i > 0; i--) {             // shuffle, then stable sort by count
        const j = Math.floor(Math.random() * (i + 1)); [ids[i], ids[j]] = [ids[j], ids[i]];
      }
      ids.sort((a, b) => (count[a] || 0) - (count[b] || 0));
      mine = ids.slice(0, per);
      as.appendRow([new Date(), name, lang, mine.join(',')]);
    }
    const answered = {};
    const an = sheet_('answers_v3', ['time', 'reviewer', 'display_name', 'lang', 'item', 'pick', 'unsure', 'note', 'details']);
    an.getDataRange().getValues().slice(1).forEach(r => {
      if (String(r[1]) === name && r[3] === lang) answered[r[4]] = {pick: r[5], unsure: r[6] === true, note: r[7], details: String(r[8] || '')};
    });
    return json_({items: mine, answered: answered});
  } finally { lock.releaseLock(); }
}

function doPost(e) {
  let r;
  try { r = JSON.parse(e.postData.contents); } catch (err) { return json_({error: 'bad json'}); }
  const picks = {correct: 1, strength: 1, wrong: 1};   // v3: verdict on the model's action
  if (!picks[r.pick]) return json_({error: 'bad pick'});
  const lock = LockService.getScriptLock();
  lock.waitLock(25000);
  try {
    sheet_('answers_v3', ['time', 'reviewer', 'display_name', 'lang', 'item', 'pick', 'unsure', 'note', 'details'])
      .appendRow([new Date(), clean_(r.reviewer, 60).toLowerCase(), clean_(r.display_name, 60),
                  clean_(r.lang, 10), clean_(r.item, 20), r.pick, r.unsure === true, clean_(r.note, 1000), clean_(r.details, 3000)]);
  } finally { lock.releaseLock(); }
  return json_({ok: true});
}
