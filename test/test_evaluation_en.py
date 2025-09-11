import json
import re

import jiwer


def clean_text(text):
    text = re.sub(r"<\|.*?\|>", "", text)  # remove special <|tags|>
    text = re.sub(r"<.*?>", "", text)  # remove xml-like tags
    return " ".join(text.split())


# Example: your JSON reference
json_str = """
{
    "AudioFileName": "001onvpmtvv6QUINrdbd4E-start-100-end-1305-chunk",
    "AudioChunk": {
        "EpisodeID": "001onvpmtvv6QUINrdbd4E",
        "AudioQuality": [
            "clear_audio"
        ],
        "InteractionStyle": "panel",
        "NumberOfSpeakers": 2,
        "Segments": [
            {
                "StartTime": 0,
                "EndTime": 9.962973404050032,
                "SpeakerID": "s1",
                "Text": "Hello and welcome to <organization>Blue Jays Today</organization> where we always have something to say about the <organization>Blue Jays</organization>. I'm your host <name>Nicholas Paleolog</name>.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 9.91934584036601,
                "EndTime": 18.479455129983485,
                "SpeakerID": "s2",
                "Text": "And I'm your host <name>Adam Peddle</name> and today we're gonna be breaking down the top five shortstop in the <organization>MLB </organization>coming into 2021 <overlap>season.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 18.16911499384496,
                "EndTime": 19.31387883673724,
                "SpeakerID": "s1",
                "Text": "<overlap>#mhm</overlap> #mhm",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 19.248335564408606,
                "EndTime": 23.45799645980867,
                "SpeakerID": "s2",
                "Text": "It's a really tough one actually, this was, we had to debate this<overlap> quite a bit this morning.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 22.927159455403384,
                "EndTime": 32.60567600083928,
                "SpeakerID": "s1",
                "Text": "<overlap>This was a </overlap> freaking nail biter you guys. This race I'm sure that all the shortstops out there are, are waiting with bated breath for this podcast<overlap></overlap> to come out.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 31.93904348367917,
                "EndTime": 32.19828946257478,
                "SpeakerID": "s2",
                "Text": "<overlap>Yes.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 32.803196746664526,
                "EndTime": 43.88904860610516,
                "SpeakerID": "s1",
                "Text": "And this race was tight. So for anyone that is mentioned I just want to let you know, you are elite. #Um, <overlap>and and yea.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 41.887763002350695,
                "EndTime": 47.948397525021385,
                "SpeakerID": "s2",
                "Text": "<overlap>Yea,</overlap> well without, but not by much. By a hair, than the other guys. Just saying.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 47.95248332785591,
                "EndTime": 48.81156318630292,
                "SpeakerID": "s1",
                "Text": "Not elite?",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 48.84930229564693,
                "EndTime": 52.547327577993585,
                "SpeakerID": "s2",
                "Text": "No no, they're elite, but not by much than the other guys that didn't make the list.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 52.56747479329421,
                "EndTime": 58.66041238801362,
                "SpeakerID": "s1",
                "Text": "Agreed, agreed. This is all very very tight and we were actually talking about it, and we'll get into it <overlap>further</overlap> ",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 57.63230304897961,
                "EndTime": 58.447943168094945,
                "SpeakerID": "s2",
                "Text": "<overlap>We'll get into it further.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 58.7305208346878,
                "EndTime": 64.55919923986896,
                "SpeakerID": "s1",
                "Text": "But I mean like, some of the guys who aren't even on the top five, would be like, the best players <overlap>on our team.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 64.39405114659813,
                "EndTime": 67.9157496682829,
                "SpeakerID": "s2",
                "Text": "<overlap>Yea, Yes seriously, seriously. But before, yes, yes.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 66.86664381704578,
                "EndTime": 73.63006396075258,
                "SpeakerID": "s1",
                "Text": "#Um, but before we get into that. #Uh please make sure to like, subscribe, comment down below, hit the notification button, you know the drill.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 73.75227907008468,
                "EndTime": 78.85029294574784,
                "SpeakerID": "s1",
                "Text": "And of course <organization>patreon </organization>three dollars a month, we will say anything you want.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 78.88307760089681,
                "EndTime": 84.32533035562405,
                "SpeakerID": "s2",
                "Text": "That's also in the description down below. Super easy to sign up. Super duper easy. Become part of the community.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 84.42368432107094,
                "EndTime": 96.85081036953655,
                "SpeakerID": "s1",
                "Text": "What wasn't super easy was to make this list, because for some guys they're out here putting up all-star performances, and these guys are saying #mm-mm sorry, not good enough.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 96.8730021137811,
                "EndTime": 98.14116645298371,
                "SpeakerID": "s2",
                "Text": "No,<overlap> no.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 98.16555422873759,
                "EndTime": 100.19883257072134,
                "SpeakerID": "s1",
                "Text": "<overlap>#Um,</overlap> you wanna start us off with an honorable mention?",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 100.23891732440282,
                "EndTime": 108.9735749462908,
                "SpeakerID": "s2",
                "Text": "Yea, yea definitely #um so we had, we ended up having like a top seven, #uh so the two guys who unfortunately didn't make the cut were",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 105.24705059258656,
                "EndTime": 105.55334544904589,
                "SpeakerID": "s1",
                "Text": "<overlap>Yea.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 109.0585496818146,
                "EndTime": 117.6013219387555,
                "SpeakerID": "s2",
                "Text": "<name>Tim Anderson</name> form the <organization>Chicago White Sox</organization>, and, this one's gonna hurt, <overlap>this one hurts,<overlap> <name>Xander Bogaerts</name> from the <organization>Boston Red Sox</organization>.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 112.34635346961991,
                "EndTime": 114.15256331972698,
                "SpeakerID": "s1",
                "Text": "<overlap>This one hurts.</overlap>",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 117.6237174359681,
                "EndTime": 118.26491850020223,
                "SpeakerID": "s1",
                "Text": "Man.",
                "PrimaryLanguage": [
                    "en-US"
                ]
            },
            {
                "StartTime": 118.2965685351521,
                "EndTime": 120.5,
                "SpeakerID": "s2",
                "Text": "#Ugh, I so badly want",
                "PrimaryLanguage": [
                    "en-US"
                ]
            }
        ]
    },
    "Speaker": [
        {
            "SpeakerID": "s1",
            "Name": "Nicholas Paleolog",
            "Gender": "male",
            "Language": [
                "en-US"
            ],
            "SpeechCharacteristics": "no_accented_speech",
            "LanguageCharacteristics": [
                "no_foreign_speech"
            ]
        },
        {
            "SpeakerID": "s2",
            "Name": "Nicholas Paleolog",
            "Gender": "male",
            "Language": [
                "en-US"
            ],
            "SpeechCharacteristics": "no_accented_speech",
            "LanguageCharacteristics": [
                "no_foreign_speech"
            ]
        }
    ]
}
"""
data = json.loads(json_str)

# Ground truth (reference)
ref_text = clean_text(
    " ".join(seg["Text"] for seg in data["AudioChunk"]["Segments"])
).lower()

# Hypothesis (model output) — put your transcription result here
hyp_text = clean_text(
    "Hello and welcome to Blue Jays Today where we always have something to say about the Blue Jays. I'm your host Nicholas Playlog. And I'm your host Adam Petal and today we're gonna be breaking down the top five shortstop in the MLB coming into 2021 season. It's a really tough one\nIt's a really tough one actually. We had to debate this quite a bit this morning. This was a freaking nail-biter, guys. This race, I'm sure that all the short stops out there are waiting with bated breath for this podcast to come out. And this race was tight. So for anyone that is mentioned, I just want to let you know\nI just want to let you know you are elite. Yeah. And and yeah, but not by much by a hair than the other guys. Just say not elite. No, no, they're elite, but not by much than the other guys who did make the list. Agreed. Agreed. This is all very, very tight. And we were actually talking about it and we'll get into it.\nWe'll get into it further, but I mean like some of the guys who aren't even on the top five would be like the best players on our team. Yeah, seriously. But before we get into that, please make sure to like, subscribe, comment down below, hit the notification button. You know the drill. And of course, Patreon, $3 a month. We will say any\nwill\n\"Mmm-mmm, sorry, not good enough.\" No, no. You want to start us off with an honorable mention? Yeah, yeah, definitely. So we ended up having like a top seven. So the two guys who unfortunately didn't make the cut were Tim Anderson from the Chicago White Sox and, this one's gonna hurt. This one hurts.\nExander Bogart from the Boston Red Sox. Man, I so badly want"
).lower()

# Calculate WER and CER
wer = jiwer.wer([ref_text], [hyp_text]) * 100
cer = jiwer.cer([ref_text], [hyp_text]) * 100

print("WER:", round(wer, 2), "%")
print("CER:", round(cer, 2), "%")
