"""Fixed Chinese cloze prompts. No test-template selection. No historical discovery is called new."""
fit={
'P0':'。总的来说，我觉得很[MASK]。',
'T1':'。我的评价是[MASK]。',
'T2':'。整体来看，感觉很[MASK]。',
'T3':'。说到这件事，我的感受是[MASK]。',
'T4':'。这次体验可以评为[MASK]。',
'T5':'。如果只用一个字评价，那就是[MASK]。'}
known={'P2':'。我给的是[MASK]评。','Grade':'。评价等级（差、中、好）：[MASK]。'}
hold={
'H1':'。我会用[MASK]来形容它。',
'H2':'。这一番话表达的态度是[MASK]。',
'H3':'。给这段内容打个等级，我选[MASK]。',
'H4':'。听完之后，我的第一印象很[MASK]。'}
prompts={**fit,**known,**hold}
assert len(prompts)==len(set(prompts.values()))==12
