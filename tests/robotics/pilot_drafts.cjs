// Optional browser smoke test. Uses synthetic observations only.
const { chromium } = require('playwright');
const fs = require('node:fs');
const assert = require('node:assert/strict');

async function checkDrafts(page) {
  const template = fs.readFileSync('tufe/robotics/annotations/pilot.html', 'utf8');
  const cfg = {seq:'fixture', video:'v', pose:'p', first:0, end:10,
    frames:[1,5,9], views:[], modes:['idle','unknown']};
  const reset = async () => {
    await page.goto('about:blank');
    await page.setContent(template.replace('/*CONFIG*/', JSON.stringify(cfg)));
    await page.evaluate(() => { ready=true; file={}; });
    await page.fill('#who','fixture-reviewer');
  };
  const download = async button => {
    const download = page.waitForEvent('download');
    await page.click(button);
    return JSON.parse(fs.readFileSync(await (await download).path(),'utf8'));
  };
  const restore = async value => {
    await page.setInputFiles('#draftFile', {name:'fixture.draft.json',mimeType:'application/json',
      buffer:Buffer.from(JSON.stringify(value))});
  };
  await reset();
  await page.selectOption('#mode','unknown');
  await page.fill('#end','5');
  await page.click('#save');
  await page.click('#next');
  await page.selectOption('#mode','idle');
  await page.fill('#note','unfinished');
  const draft=await download('#draft');
  assert.equal(draft.frame_id,5);
  assert.equal(draft.intervals.lh.length,1);
  assert.equal(draft.intervals.rh.length,0);
  await reset();
  for (const bad of [{video_sha256:'other'},{annotator_id:'other'},{format:'pilot_first_pass'},
      {intervals:{lh:[...draft.intervals.lh,...draft.intervals.lh],rh:[]}}]) {
    await restore({...draft,...bad});
    await page.waitForFunction(()=>document.querySelector('#message').textContent.startsWith('Could not resume'));
    assert.equal(await page.locator('#log button').count(),0);
    await page.evaluate(()=>say(''));
  }
  await restore(draft);
  await page.waitForFunction(()=>ready && index===1);
  assert.equal(await page.inputValue('#note'),'unfinished');
  assert.equal(await page.inputValue('#start'),'5');
  await page.click('#cancel');
  await page.click('#download');
  assert.match(await page.textContent('#message'),/incomplete/);
  await page.click('#log button');
  await page.click('#last');
  const edit=await download('#draft');
  await reset();
  await restore(edit);
  await page.waitForFunction(()=>ready && editing!==null);
  await page.click('#save');
  await page.selectOption('#hand','rh');
  await page.selectOption('#mode','unknown');
  await page.click('#last');
  await page.click('#save');
  page.once('dialog',dialog=>dialog.accept());
  const result=await download('#download');
  assert.deepEqual(Object.keys(result),['lh','rh']);
  for(const h of ['lh','rh']){
    assert.equal(result[h][0].review_status,'pilot_first_pass');
    assert.equal(result[h][0].end_frame,10);
  }
}
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM});
  try {
    const page=await browser.newPage();
    page.setDefaultTimeout(15000);
    await checkDrafts(page);
    console.log('Draft round trip, rejection checks, editing and first-pass export passed.');
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
