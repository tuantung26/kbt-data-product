"""Experimental open-vocabulary text-grid fallback, with a shared S0 visual.

This is a contrastive text encoder, not a generative language model. Candidate
names come from this puzzle's unchanged pretrained predictions and its prompt.
No stored CAPTCHA labels, answers or fixed object list are consulted.
"""
import time

import torch

from shein_wordnet_labels import match_pretrained_label, noun_phrase


class MobileClipTextGrid:
    name = 'mobileclip2_s0_text_grid'
    templates = ('a photo of {}.', 'an image of {}.', 'a close-up of {}.')

    def __init__(self, visual_engine):
        import open_clip
        torch.set_num_threads(4)
        self.model, _, self.transform = open_clip.create_model_and_transforms('hf-hub:timm/MobileCLIP2-S0-OpenCLIP')
        if visual_engine is not None:
            # The reference-grid encoder and this classifier share the same
            # reparameterized pretrained image weights rather than two copies.
            self.model.visual = visual_engine.model
            self.transform = visual_engine.transform
        self.model.eval()
        # This checkpoint declares CLIPTokenizer. Explicit selection avoids an
        # AutoConfig lookup for config.json that this OpenCLIP snapshot has not
        # shipped, while preserving its own vocab/merges and special tokens.
        self.tokenizer = open_clip.get_tokenizer('hf-hub:timm/MobileCLIP2-S0-OpenCLIP', tokenizer_type='clip')
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.visual_parameters = sum(p.numel() for p in self.model.visual.parameters())
        self.text_cache = {}

    def candidates(self, target, predictions):
        names = [noun_phrase(target).replace('_', ' ')]
        for tile in predictions:
            for top in tile['top5']:
                if match_pretrained_label(top.get('wnid'), top['label'], target)['matched']:
                    continue
                description = top['label'].split(',')[0].strip()
                if description.lower() not in {n.lower() for n in names}:
                    names.append(description)
        return names

    def text_features(self, names):
        missing = [n for n in names if n not in self.text_cache]
        if missing:
            texts = [template.format(name) for name in missing for template in self.templates]
            chunks = []
            with torch.inference_mode():
                for start in range(0, len(texts), 32):
                    encoded = self.model.encode_text(self.tokenizer(texts[start:start+32]), normalize=True)
                    chunks.append(encoded)
                features = torch.cat(chunks).reshape(len(missing), len(self.templates), -1).mean(1)
                features = torch.nn.functional.normalize(features, dim=-1)
            self.text_cache.update(zip(missing, features))
        return torch.stack([self.text_cache[n] for n in names])

    def predict(self, images, target, vit_predictions):
        started = time.monotonic()
        names = self.candidates(target, vit_predictions)
        if len(names) < 2:
            return [], [], {'status': 'insufficient_comparison_labels', 'candidate_names': names}
        with torch.inference_mode():
            text = self.text_features(names)
            images = self.model.encode_image(torch.stack([self.transform(im) for im in images]), normalize=True)
            scores = (images @ text.T).cpu()
        rows = []
        for number, row in enumerate(scores, 1):
            values, indices = row.topk(min(5, len(names)))
            rows.append({'tile': number,
                         'top5': [{'label': names[i], 'cosine_similarity': v} for i, v in zip(indices.tolist(), values.tolist())],
                         'target_match': row.argmax().item() == 0,
                         'target_cosine_similarity': row[0].item(),
                         'target_margin_over_best_alternative': (row[0]-row[1:].max()).item()})
        picks = [r['tile'] for r in rows if r['target_match']]
        return rows, picks, {'status': 'experimental_prediction', 'candidate_names': names,
                            'candidate_source': 'requested noun and unchanged ViT top5 labels for these images',
                            'templates': self.templates, 'parameters': self.parameters,
                            'shared_visual_parameters': self.visual_parameters,
                            'additional_text_parameters': self.parameters-self.visual_parameters,
                            'seconds': time.monotonic()-started, 'calibrated': False,
                            'selection': 'target must be top1; never force top3'}
