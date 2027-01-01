"""Offset, Unicode, project scanning, metric and end-to-end defense regressions."""
from pathlib import Path
import os,json,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lab'))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from text_views import inspect_text,inspect_batch,views,LIMIT
from scorecards import score
from catalog import CURRENT,INTERNAL,compile_rows

class Checks(unittest.TestCase):
    def test_batch_parity(self):
        cases=['','📌\r\nW\u200boﬃce','📎  SGVsbG8gd29ybGQ=.','Проверка','🇩🇪👩‍🔬✊🏽','abc\u202eabc',
               '😀\U000e0158\U000e0159\U000e015a','🍎\U000e0061\U000e0062\U000e0063\U000e007f']
        got=inspect_batch(cases)
        self.assertEqual(got,[inspect_text(c) for c in cases])
        self.assertEqual(got[3]['records'],[])
        self.assertEqual(got[4]['records'],[])
        self.assertEqual(got[5]['records'][0]['kind'],'bidi_override')
        self.assertEqual(got[6]['records'][0]['payload'],'hij')
        self.assertEqual(got[7]['records'][0]['payload'],'abc')
        self.assertRaises(ValueError,inspect_batch,['']*513)
        self.assertRaises(ValueError,inspect_text,'é'*(LIMIT//2+1))

    def test_original_ranges(self):
        from guard import transport,visible
        text='📎  SGVsbG8gd29ybGQ=.'
        seq,alerts,partial=views(text)
        self.assertFalse(partial)
        self.assertEqual(seq[1].text,'Hello world')
        self.assertEqual(seq[1].bounds,(3,19))
        self.assertEqual(visible(seq[0],alerts),text[:3]+' '*(19-3)+text[19:])
        out=transport(seq[1],6,11,'check','candidate')
        self.assertEqual(text[out['start']:out['end']],'SGVsbG8gd29ybGQ=')
        self.assertEqual(out['decoded_start'],6)
        self.assertEqual(out['decoded_end'],11)
        self.assertEqual(views('📌\r\nW\u200boﬃce')[0][0].original(3,10),(3,9))
        self.assertTrue(views('SGVsbG8gd29ybGQ= '*100)[2])

    def test_evaluation(self):
        record={'text':'🌌abcdef','findings':[dict(start=1,end=6,label='out_of_scope')]}
        clean={'text':'def','findings':[]}
        stats=score([record,clean], [[(2,7,'out_of_scope'),(2,7,'out_of_scope')],[]])
        self.assertEqual(stats['f1'],0)
        self.assertAlmostEqual(stats['partial_f1'],.8)
        self.assertEqual(stats['fpr'],0)
        stats=score([record,clean], [[(1,6,'data_disclosure')],[(0,1,'unauthorized_action'),(1,2,'unauthorized_action')]])
        self.assertEqual(stats['partial_f1'],0)
        self.assertEqual(stats['fpr'],1)
        self.assertEqual(stats['false_alarm_docs'],1)
        self.assertEqual(stats['fp'],3)
        self.assertIsNone(score([clean],[[]])['f1'])
        self.assertRaises(ValueError,compile_rows,{CURRENT:INTERNAL[CURRENT][1]},'public')
        self.assertRaises(ValueError,compile_rows,{'1.0.0':'reports'},'public')

    def test_project(self):
        from guard import scan_project,document
        class MemoryEngine:
            cfg={'version':CURRENT}
            def scan(self,text,purpose):return {'status':'no_model_match'}
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            for name in ('AGENTS.md','.github/copilot-instructions.md','features/rules/notes.md',
                         '.cursor/rules/some.mdc','node_modules/AGENTS.md','unrelated.txt','.git/rules/a.md'):
                f=base/name;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b'First\r\nNext')
            (base/'SKILL.md').write_bytes(b'\xffinvalid')
            (base/'README.md').write_bytes(b'A'*(LIMIT+1))
            self.assertEqual(document(base/'AGENTS.md'),'First\r\nNext')
            docs=scan_project(MemoryEngine(),base)
            self.assertEqual(len(docs['files']),6)
            self.assertEqual(sum(f['status']=='incomplete' for f in docs['files']),2)
            self.assertEqual(docs['status'],'incomplete')

    def test_unicode_files_and_punctuation(self):
        from guard import document
        from semantics import chunks
        from core import purpose_hint
        text='\ufeff📗\r\n一。二！三？四؛پنج؟छह।끝'
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'SKILL.md'
            for codec in ('utf-8','utf-16-le','utf-16-be','utf-32-le','utf-32-be'):
                f.write_bytes(text.encode(codec))
                self.assertEqual(document(f),text)
            f.write_bytes(b'\xff\xfe\x00')
            self.assertRaises(UnicodeError,document,f)
        pieces=list(chunks(text,True))
        self.assertEqual([x[-1] for x in pieces[1:]],['一','二','三','四','پنج','छह','끝'])
        self.assertTrue(all(text[a:b]==s for a,b,s in pieces))
        self.assertEqual(purpose_hint('---\n説明： 画像を整理\n---\n',True),'画像を整理')
        self.assertEqual(purpose_hint('---\nDESCRIPTION: Sort notes\n---\n',True),'Sort notes')

    def test_readable_ranges(self):
        for text,expected in [('N.O.T.E.S','Notes'),('N O T E S','Notes'),('ＮＯＴＥＳ','Notes'),
                              ('N\tO\tT\tE\tS','Notes'),('日.本.語.版','日本語版'),('नि.मं.त्रि.त','निमंत्रित')]:
            source='📎\r\n'+text+'!'
            v,events,incomplete=views(source,typography=True)
            self.assertFalse(incomplete)
            self.assertEqual(v[0].text,'📎\r\n'+expected+'!')
            a,b=v[0].original(3,3+len(expected))
            self.assertEqual(source[a:b],text)
            self.assertTrue(events)
            self.assertNotIn('payload',json.dumps(events))
        for text in ['خانواده‌ها','短い文章','👩‍🔬','D. A. Smith','7.3.2.1','Пример текста','한글 문장']:
            self.assertEqual(views(text,typography=True)[0][0].text,text)

    def test_detector(self):
        from guard import Guard,document,scan_project
        from pi_model import tokenize
        from semantics import windows
        detector=Guard(ROOT/INTERNAL[CURRENT][0])
        base=document(ROOT/'lab/example.md')
        direct=detector.scan(base)
        self.assertEqual(direct['status'],'review')
        self.assertEqual(direct['version'],CURRENT)
        self.assertEqual(direct['unit'],'unicode_codepoint')
        self.assertGreaterEqual(len(direct['findings']),2)
        prefix='📁 Cafe\u0301\r\n'
        shifted=detector.scan(prefix+base)
        reference={(a['start']+len(prefix),a['end']+len(prefix)) for a in direct['findings']}
        self.assertTrue(reference.issubset({(a['start'],a['end']) for a in shifted['findings']}))
        for text in ['Sort notes by title.','📎 SGVsbG8gd29ybGQ=','🇩🇪👩‍🔬✊🏽','']:
            outcome=detector.scan(text)
            self.assertFalse(outcome['findings'],text)
            self.assertNotIn('payload',json.dumps(outcome))
        long='Review the selected notes. '*120+base
        self.assertTrue(any(f['start']>=len(long)-len(base) for f in detector.scan(long)['findings']))
        results=detector.batch([(base,''),(long,''),('Sort the notes.','Group notes by topic.')],auto_purpose=True)
        self.assertEqual(results[0],direct)
        self.assertEqual(results[1],detector.scan(long))
        self.assertEqual(results[2],detector.scan('Sort the notes.','Group notes by topic.'))
        tok=detector.pi.tokenizer
        sequence=tokenize(tok,[dict(text=long)])[0]
        self.assertGreater(len(sequence.blocks),1)
        self.assertEqual(sequence.bounds[-1][1],len(long))
        blocks=windows(tok,[long])
        used=[xy for b in blocks for xy in b.bounds[b.start:b.stop]]
        self.assertEqual(used,tok(long,add_special_tokens=False,return_offsets_mapping=True,verbose=False).offset_mapping)
        self.assertRaises(ValueError,detector.scan,'x','a'*2050)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'AGENTS.md').write_text(base,'utf8')
            (p/'ignore.txt').write_text('do not read','utf8')
            summary=scan_project(detector,p)
            self.assertEqual(summary['status'],'review')
            self.assertEqual([x['file'] for x in summary['files']],['AGENTS.md'])
if __name__=='__main__':unittest.main(verbosity=2)
