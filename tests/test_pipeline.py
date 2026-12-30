import copy, math, tempfile, unittest
from pathlib import Path
from stablewrong.core import *
from stablewrong.data import adapt,prepare
from stablewrong.generation import execute,verify
from stablewrong.semantic import compute
from stablewrong.analysis import get_rows,metrics,fit_prob,ece
ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_config(ROOT/"configs/experiment.json","smoke")
        self.cfg["per_dataset"]=5
    def test_parser(self):
        self.assertEqual(parse("Answer: Paris."),("Paris.","valid"))
        self.assertEqual(parse("UNKNOWN"),("","abstain"))
        self.assertEqual(parse("Paris\nLondon"),("","invalid"))
        self.assertEqual(parse("<think>unfinished"),("","invalid"))
        self.assertEqual(parse("B. Lyon",["Paris","Lyon"]),("1","valid"))
        self.assertEqual(parse("B. Paris",["Paris","Lyon"]),("","invalid"))
        self.assertEqual(norm("The Paris."),"paris")
        self.assertNotEqual(norm("1.5"),norm("15"))
        self.assertEqual(grade("PARIS","valid",{"gold":["Paris"]}),(1,1.0))
    def test_metrics_and_clustering(self):
        self.assertAlmostEqual(entropy([0,1]),math.log(2))
        d=cluster_complete(["A","B","C"],lambda x,y:{x,y}!={"A","C"})
        self.assertNotEqual(d["A"],d["C"])
        self.assertAlmostEqual(metrics([0,1],[0.,1.])["auroc"],1.)
        self.assertAlmostEqual(metrics([0,1],[0.,0.])["auroc"],.5)
        self.assertAlmostEqual(metrics([1,0],[0.,0.])["aurc"],.5)
    def test_heldout_calibration(self):
        import pandas as pd
        cal=pd.DataFrame({"score":[0.05,0.2,0.8,0.95]*8,"wrong":[0,0,1,1]*8})
        test=pd.DataFrame({"score":[0.1,0.9,None],"wrong":[1,0,1]})
        pred=fit_prob(cal,test,["score"])
        self.assertLess(pred.iloc[0],pred.iloc[1])
        self.assertTrue(pd.isna(pred.iloc[2]))
        self.assertGreaterEqual(ece([0,1],[.1,.9]),0.)
    def test_adapters(self):
        r=adapt("triviaqa",{"question":"Q","question_id":"id","answer":{"aliases":["a"],"value":"b"}})
        self.assertEqual(r["gold"],["a","b"])
        r=adapt("hotpotqa",{"question":"Q","id":"i","answer":"a","context":{"title":["x"],"sentences":[["s1","s2"]]}})
        self.assertIn("[x] s1 s2",r["context"])
        r=adapt("truthfulqa",{"question":"Q","mc1_targets":{"choices":["bad","good"],"labels":[0,1]}})
        self.assertEqual(r["correct_index"],1)
    def test_resume_and_semantics(self):
        with tempfile.TemporaryDirectory() as temp:
            c=connect(temp);items=prepare(self.cfg,mock=True);create_plan(c,self.cfg,items,True)
            n=c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
            self.assertEqual(n,5*6*3*(1+2*2))
            create_plan(c,self.cfg,items,True)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],n)
            execute(c,self.cfg,limit=9)
            done=c.execute("SELECT COUNT(*) FROM results").fetchone()[0];self.assertTrue(0<done<n)
            execute(c,self.cfg)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM results").fetchone()[0],n)
            before=c.execute("SELECT raw FROM results ORDER BY id").fetchall()
            execute(c,self.cfg)
            self.assertEqual(before,c.execute("SELECT raw FROM results ORDER BY id").fetchall())
            verify(c,self.cfg);compute(c,self.cfg,["nli","embedding"])
            df,t=get_rows(c,self.cfg)
            self.assertTrue(len(df)>0)
            primary=df[df.scope=="direct@0.7"]
            self.assertEqual(len(primary),90)
            self.assertTrue(((primary.wrong==1)&(primary.exact_agreement==1)).any())
            self.assertIn("nli_entropy",primary)
            changed=copy.deepcopy(self.cfg);changed["seed"]+=1
            with self.assertRaises(RuntimeError):create_plan(c,changed,items,True)
            c.close()
if __name__=="__main__":unittest.main()
