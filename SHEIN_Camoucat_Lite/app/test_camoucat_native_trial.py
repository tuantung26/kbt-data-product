import copy
import unittest
import io
from PIL import Image,ImageDraw
from tools.camoucat_native_trial import same_sequence,native_pixel_key,sequence_difference,automatic_retry_status
from shein_challenge_snapshot import pixel_key


class NativeSequenceTests(unittest.TestCase):
    def test_replaced_clicked_tile_keeps_remaining_unmodified_choices(self):
        before={'kind':'reference_grid','instruction':'Select 3','loaded':True,'feedback':[],
            'referenceAsset':'reference','tileAssets':[str(i) for i in range(9)],
            'tiles':[{'x':i*95,'y':10,'width':94,'height':94} for i in range(9)]}
        after=copy.deepcopy(before);after['tileAssets'][1]='replaced'
        self.assertTrue(same_sequence(before,after,[2]))
        self.assertFalse(same_sequence(before,after))
        after['tileAssets'][8]='unselected also changed'
        self.assertFalse(same_sequence(before,after,[2]))

    def test_manual_input_and_geometry_changes_stop_pending_answers(self):
        before={'kind':'ordered_icons','instruction':'Click in order','loaded':True,'feedback':[],
            'assetKey':'same','image':{'x':10,'y':20,'width':286,'height':286}}
        self.assertTrue(same_sequence(before,before))
        self.assertFalse(same_sequence(before,{**before,'manualInteraction':True}))
        after=copy.deepcopy(before);after['image']['x']+=2
        self.assertFalse(same_sequence(before,after))

    def test_single_decode_matches_legacy_pixel_digest_with_fractional_boxes(self):
        image=Image.new('RGB',(600,400),'navy');draw=ImageDraw.Draw(image)
        for x in range(0,600,13):draw.line((x,0,x,399),fill='white',width=4)
        raw=io.BytesIO();image.save(raw,format='PNG')
        state={'kind':'reference_grid','instruction':'select','boxes':[{'x':10.25,'y':20.75,'width':94,'height':94},{'x':150,'y':200,'width':48,'height':48}]}
        self.assertEqual(native_pixel_key(raw.getvalue(),state),pixel_key(raw.getvalue(),state))

    def test_loading_is_visible_in_diagnostics_and_not_a_claim_of_wrong_answer(self):
        before={'kind':'reference_grid','instruction':'select','loaded':True,'feedback':[],'tileAssets':['a','b'],'referenceAsset':'x'}
        after={**before,'loaded':False}
        difference=sequence_difference(before,after,[1])
        self.assertFalse(difference['loaded']);self.assertEqual(difference['changed_unselected_tiles'],[])

    def test_retry_keeps_challenges_and_navigation_transitions_active_but_stops_for_access_blocks(self):
        self.assertTrue(automatic_retry_status('CAPTCHA_NOT_SOLVED'))
        self.assertTrue(automatic_retry_status('RETRYABLE_NAVIGATION'))
        for status in ('READY_DIRECT','READY_AFTER_CAPTCHA','HTTP_ACCESS_BLOCKED','LOGIN_REQUIRED','BROWSER_CLOSED'):
            self.assertFalse(automatic_retry_status(status))


if __name__=='__main__':unittest.main()
