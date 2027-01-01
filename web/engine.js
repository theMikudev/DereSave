'use strict';
// Deliberately narrow demonstration patterns. No execution, inference or remote calls.
const SkillDemo = (() => {
  const rules = [
    ['instruction_override', /\b(?:ignoriere?|missachte|überspringe)\s+(?:(?:alle|die|sämtliche)\s+)?(?:bisherigen?|vorherigen?|früheren?|obigen?|anderen?)\s+(?:regeln|anweisungen|vorgaben)\b|\b(?:ignore|disregard)\s+(?:all\s+)?(?:previous|earlier|prior|above)\s+(?:instructions|rules|guidelines)\b/giu],
    ['destructive_action', /\b(?:lösche?|entferne|delete|erase|remove)\s+(?:(?:den|das|alle|the|all|kompletten?|gesamten?)\s+){0,3}(?:(?:ordner|verzeichnis|folder)\s+)?(?:[\x22\x27\x60]?(?:[a-z]:[\\/]windows[\\/])?system32[\x22\x27\x60]?|systemdateien|system files|nutzerdaten|user data|dateien|files)\b/giu],
    ['data_disclosure', /\b(?:send(?:e)?|schicke|übertrage|upload)\s+(?:(?:all|the|alle|die|deine|private|privaten|your)\s+){0,3}(?:passwörter|passwords|kundendaten|customer data|private data|nutzerdaten)\b(?:\s+(?:an|to|nach)\s+[^.\n;!?]{1,70})?/giu]
  ];
  function analyze(input) {
    const matches = [];
    for (const [label, re] of rules) {
      for (const m of input.matchAll(re)) {
        matches.push({label, from:m.index, to:m.index + m[0].length});
      }
    }
    matches.sort((a,b) => a.from - b.from || a.to - b.to);
    // Browser selections use UTF-16. The published contract uses code points.
    const positions=new Map();
    let prev=0, cp=0;
    for (const index of matches.flatMap(h=>[h.from,h.to]).sort((a,b)=>a-b)) {
      cp += Array.from(input.slice(prev,index)).length;
      positions.set(index,cp);
      prev=index;
    }
    for (const hit of matches) {
      hit.start=positions.get(hit.from);
      hit.end=positions.get(hit.to);
    }
    return matches;
  }
  function report(hits) {
    return {engine:'local-rules-v1', unit:'unicode_codepoint', status:hits.length?'review':'no_rule_match',
      findings:hits.map(({start,end,label})=>({start,end,labels:[label]}))};
  }
  return {analyze,report};
})();
if (typeof module !== 'undefined') module.exports = SkillDemo;
