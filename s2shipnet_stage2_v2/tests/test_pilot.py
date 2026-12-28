import importlib.util
import unittest
import numpy as np
from ..models.sgplg import robust_scale,box_iou,nms,saliency_maps,candidates
from ..scripts.metrics import measure
from ..scripts.run_sgplg_pilot import validate_config,load_json,PACKAGE,sample_records

class PilotTest(unittest.TestCase):
    def test_scale(self):
        self.assertTrue(np.all(robust_scale(np.ones((3,3)))==0))
        out=robust_scale(np.arange(100).reshape(10,10))
        self.assertEqual(out.max(),1);self.assertEqual(out.min(),0)

    def test_iou_nms(self):
        a=[0,0,0.5,0.5];b=[0.25,0.25,0.75,0.75]
        self.assertAlmostEqual(box_iou(a,b),1/7)
        self.assertEqual(len(nms([{'xyxy':a,'score':.9},{'xyxy':a,'score':.8},{'xyxy':b,'score':.7}],.5,300)),2)

    def test_one_to_one(self):
        a=[0,0,.5,.5];b=[.5,.5,1,1]
        result=measure({'r':[{'xyxy':a,'score':.9},{'xyxy':a,'score':.8},{'xyxy':b,'score':.7}]},{'r':[a,b]})
        self.assertEqual((result['tp'],result['fp'],result['fn']),(2,1,0))
        self.assertAlmostEqual(result['f1'],.8)
        self.assertTrue(0<=result['ap50']<=1)
        perfect=measure({'r':[{'xyxy':a,'score':1}]},{'r':[a]})
        self.assertEqual(perfect['ap50'],1)

    def test_calibration_partition(self):
        c=validate_config(load_json(PACKAGE/'configs/sgplg_pilot.json'))
        r=[{'record_id':f'R{i}','source_type':'real'} for i in range(676)]+[{'record_id':f'S{i}','source_type':'synthetic'} for i in range(928)]
        a=sample_records(r,c);b=sample_records(r,c)
        self.assertEqual(a,b);self.assertEqual(len(a),128)
        self.assertEqual(len({v[0]['record_id'] for v in a}),128)
        self.assertTrue(all(x[0]['source_type']=='real' for x in a[:96]))

    @unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV unavailable')
    def test_opencv_contract(self):
        c=validate_config(load_json(PACKAGE/'configs/sgplg_pilot.json'))
        im=np.full((1024,1024),.05,np.float32);im[200:215,300:330]=.9
        f=np.zeros((192,64,64),np.float32);f[:,12:14,18:21]=.2
        fs,ss=saliency_maps(im,f)
        self.assertEqual(fs.shape,(1024,1024));self.assertEqual(ss.shape,(1024,1024))
        for p in c['profiles']:
            pred=candidates(fs,ss,p,c)
            self.assertTrue(all(0<=v<=1 for b in pred for v in b['xyxy']))
        # A known filled rectangle should survive morphology and map correctly.
        sal=np.zeros((1024,1024),np.float32);sal[100:120,200:240]=.9
        pred=candidates(sal,sal,c['profiles'][0],c)
        self.assertEqual(len(pred),1)
        self.assertAlmostEqual(pred[0]['xyxy'][0],200/1024)
        self.assertAlmostEqual(pred[0]['xyxy'][2],240/1024)
        self.assertGreater(pred[0]['score'],.8)

if __name__=='__main__': unittest.main()
