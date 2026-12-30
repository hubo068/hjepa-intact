"""Faults injected into isolated copies of the daily CPU trial, never A10 data."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import science_checks as gates
import science_example as toy


class ScienceChecks(unittest.TestCase):
    def setUp(self):
        self.plan = toy.plan("fixture_negative")
        self.s = self.plan["research"]
        fits = [toy.train(g, toy.STEPS) for g in toy.GROUPS]
        episodes = [toy.episode(f,i,self.s) for i in toy.ROOTS for f in fits]
        # JSON round-trip also separates raw/decoded and safe/sent references.
        self.b = json.loads(json.dumps(dict(domain="fixture", stage="verify", fits=fits, episodes=episodes)))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.outputs = {stage:self.root/stage for stage in gates.PHASES}
        for p in self.outputs.values():
            p.mkdir()
        self.paths = {k:self.outputs[k]/name for k,name in
                      [("fit","fit.json"),("evaluate","evaluate.json"),("verify","observations.json")]}

    def write(self):
        for stage,path in self.paths.items():
            doc = {"domain":self.s["domain"], "stage":stage}
            if stage in ("fit", "verify"):
                doc["fits"] = self.b["fits"]
            if stage in ("evaluate", "verify"):
                doc["episodes"] = self.b["episodes"]
            path.write_text(json.dumps(doc),encoding="utf8")

    def accept(self):
        return gates.accept(self.plan,self.root,self.outputs)

    def test_normal_negative_results_and_receipts(self):
        self.write()
        result = self.accept()
        self.assertEqual(result.pop("evidence"), {k:gates.digest(p) for k,p in self.paths.items()})
        self.assertEqual(result, gates.validate_trial(self.s,self.b))
        self.assertEqual(result["independent_layouts"], 2)
        self.assertEqual(result["counts"][toy.TASK], {"Linear":0, "Affine":1})
        self.assertEqual(result["execution"], dict(failed=3, packets=4, safety=14, rule=0))

    def test_forged_evidence(self):
        for stage, change, error in [
            ("verify",lambda d:d["episodes"][0].update(success=True),"changed episodes"),
            ("verify",lambda d:d["fits"][0].update(offline_error=0),"changed fits"),
            ("fit",lambda d:d["fits"].reverse(),"changed fits"),
            ("evaluate",lambda d:d["episodes"].reverse(),"changed episodes"),
            ("evaluate",lambda d:d["episodes"][0].update(success=0),"changed episodes"),
            ("evaluate",lambda d:d.update(domain="isaac"),"wrong evidence source"),
            ("verify",lambda d:d.update(stage="evaluate"),"wrong evidence source"),
        ]:
            with self.subTest(stage=stage,error=error):
                self.write()
                path = self.paths[stage]
                d = gates.load(path)
                change(d)
                path.write_text(json.dumps(d),encoding="utf8")
                with self.assertRaisesRegex(ValueError,error):
                    self.accept()
        self.write()
        path = self.paths["fit"]
        path.write_text('{"stage":"fit",'+path.read_text(encoding="utf8")[1:],encoding="utf8")
        with self.assertRaisesRegex(ValueError,"duplicate JSON key"):
            self.accept()
        path.unlink()
        with self.assertRaisesRegex(ValueError,"missing trial evidence"):
            self.accept()

    def test_file_weights_bound_to_outputs_and_contents(self):
        f = self.b["fits"][0]
        f["weight_file"] = "linear.json"
        p = self.outputs["fit"]/f["weight_file"]
        p.write_bytes(json.dumps(f.pop("parameters"), sort_keys=True).encode())
        self.write()
        with self.assertRaisesRegex(ValueError,"unregistered weight"):
            self.accept()
        next(t for t in self.plan["tasks"] if t["id"]=="fit")["outputs"].append(p.name)
        self.assertEqual(self.accept()["execution"]["failed"],3)
        p.write_bytes(b"wrong version")
        with self.assertRaisesRegex(ValueError,"wrong fitted weight"):
            self.accept()

    def test_preflight_data_and_protocol(self):
        for key,value,error in [
            ("blind",["1"],"overlap"), ("dev",[101],"overlap"), ("train",[1,1],"duplicates"),
            ("blind_access",True,"blind"), ("normalization","dev","blind"),
            ("inputs",["robot","object_truth"],"privileged"), ("domain","real","robotics"),
            ("layouts",[101,101],"duplicates"), ("layouts",[101,True],"invalid IDs"),
            ("seeds",[17,17],"duplicates"), ("sample_unit","episode","sample unit"),
            ("alpha",.10,"scoring rule"), ("packets",True,"scoring rule"),
            ("primary",["Affine-unknown"],"unknown paired"), ("new_modules",[],"missing new"),
            ("ablations",{"bias":["Linear","Affine"]},"isolated ablation"),
        ]:
            p = deepcopy(self.plan)
            p["research"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,error):
                gates.preflight(p,self.root)
        for phase in gates.PHASES[1:]:
            p = deepcopy(self.plan)
            next(t for t in p["tasks"] if t["id"]==phase)["needs"] = []
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError,"unprotected"):
                gates.preflight(p,self.root)

    def test_ablation_and_module_inventory(self):
        for change,error in [
            (dict(aux_only=["bias"]),"auxiliary used online"),
            (dict(trainable=["slope","bias","confounder"]),"confounded ablation"),
            (dict(online=["slope","slope"]),"invalid module set"),
            (dict(losses=[True,0,0]),"invalid loss mask"),
        ]:
            p = deepcopy(self.plan)
            p["research"]["models"]["Affine"].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError,error):
                gates.preflight(p,self.root)
        for name,losses in gates.FAMILY.items():
            p = deepcopy(self.plan)
            s = p["research"]
            s["models"][name] = s["models"].pop("Affine")
            s["groups"] = ["Linear",name]
            s["primary"] = [name+"-Linear"]
            s["ablations"]["bias"] = [name,"Linear"]
            model = s["models"][name]
            model.update(actor="BC" if name=="BC" else "INTACT",losses=list(losses))
            gates.preflight(p,self.root)
            model["losses"][0] ^= 1
            with self.subTest(group=name), self.assertRaisesRegex(ValueError,"ablation mismatch"):
                gates.preflight(p,self.root)

    def test_gradient_initialization_data_draw_and_weight(self):
        for key,value,error in [
            ("steps",toy.STEPS+1,"step mismatch"), ("losses",[0,1,0],"loss"),
            ("gradients",dict(slope=0),"gradient"), ("gradients",dict(slope=True),"gradient"),
            ("offline_error",float("inf"),"offline"), ("parameters",dict(slope=.1),"fingerprint"),
            ("weight","z"*64,"fitted weight"), ("weight_file","extra.bin","one weight source"),
            ("seed",77,"unexpected"),
        ]+[(k,"e"*64,"unmatched") for k in ("shared_init","draw","data","normalization_sha256")]:
            b = deepcopy(self.b)
            b["fits"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,error):
                gates.validate_trial(self.s,b)

    def test_paired_coverage_and_control(self):
        for key,value,error in [
            ("layout",901,"foreign"), ("start","e"*64,"unequal start"),
            ("success",1,"scientific result"), ("weight","e"*64,"wrong deployed"),
            ("reason"," ","negative outcomes"), ("active",{"slope":0},"bypass"),
            ("active",{"slope":float("nan")},"bypass"), ("packets",[],"packet coverage"),
        ]+[(k,"different","changed control") for k in ("permissions","safety","clock","action_origin","score")]:
            b = deepcopy(self.b)
            b["episodes"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,error):
                gates.validate_trial(self.s,b)
        for field in ("fits","episodes"):
            for duplicate in (True,False):
                b = deepcopy(self.b)
                if duplicate:
                    b[field].append(b[field][0])
                else:
                    b[field].pop()
                with self.subTest(field=field,duplicate=duplicate), self.assertRaises(ValueError):
                    gates.validate_trial(self.s,b)

    def test_dual_arm_fifth_step_and_handoff(self):
        for stage in ("raw","decoded","rule","safe","sent","feedback"):
            for change in (lambda a:a.pop(), lambda a:a[4].pop(),
                           lambda a:a[4].__setitem__(13,float("nan")),
                           lambda a:a[0].__setitem__(0,True)):
                b = deepcopy(self.b)
                change(b["episodes"][0]["packets"][0][stage])
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError,"dual-arm packet"):
                    gates.validate_trial(self.s,b)
        p = self.b["episodes"][0]["packets"][0]
        p["sent"][4][13] += .01
        with self.assertRaisesRegex(ValueError,"command mismatch"):
            gates.validate_trial(self.s,self.b)
        p["sent"] = deepcopy(p["safe"])
        p["rule"][4][13] += .01
        with self.assertRaisesRegex(ValueError,"unexplained"):
            gates.validate_trial(self.s,self.b)
        p["override_reason"] = "fixture overwrite"
        with self.assertRaisesRegex(ValueError,"autonomous"):
            gates.validate_trial(self.s,self.b)
        self.s["autonomous"] = False
        self.assertEqual(gates.validate_trial(self.s,self.b)["execution"]["rule"],1)

    def test_future_or_unannounced_observation(self):
        for change in (lambda p:p.update(observation_max=1), lambda p:p.update(decision=True),
                       lambda p:p.update(inputs=["robot","future"]), lambda p:p.update(score_truth=0),
                       lambda p:p.pop("robot"), lambda p:p.update(inputs=["robot","robot"])):
            b = deepcopy(self.b)
            change(b["episodes"][0]["packets"][0])
            with self.assertRaisesRegex(ValueError,"input"):
                gates.validate_trial(self.s,b)

    def test_duplicate_or_reversed_packets(self):
        self.s["packets"] = 2
        for row in self.b["episodes"]:
            p = row["packets"][0]
            row["packets"].append(dict(deepcopy(p),decision=5))
        self.assertEqual(gates.validate_trial(self.s,self.b)["execution"]["packets"],8)
        for t in (0,6):
            self.b["episodes"][0]["packets"][0]["decision"] = t
            self.b["episodes"][0]["packets"][1]["decision"] = 0
            with self.assertRaisesRegex(ValueError,"out-of-order"):
                gates.validate_trial(self.s,self.b)


if __name__=="__main__":
    unittest.main()
