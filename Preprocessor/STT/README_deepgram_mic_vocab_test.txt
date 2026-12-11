Deepgram microphone + vocabulary-correction laptop test
======================================================

See the project README.md (section 3 and 5) for the full test guide.

Files
-----
- deepgram_mic_vocab_test.py: streams microphone audio to Deepgram Nova-3 (with keyterm hints for
  names and technical terms), assembles each speaking turn (ends after 1.8 s of silence) and prints
  the raw transcript beside the corrected transcript the interview LLM receives.
  Also imported by Integrator/integrator.py and exported to C for the ESP32 firmware.
- interviewer_vocab.txt: the exact vocabulary of the trained interview LLM.
- The four generator files (generate_data_v3.py, gen_pools.py, gen_projects.py, gen_work.py) are read
  from ../../LLM automatically (or from this folder if you copy them here).

Run (from the project root)
---------------------------
    python3 -m pip install -r Preprocessor/STT/requirements.txt
    export DEEPGRAM_API_KEY='YOUR_DEEPGRAM_API_KEY'

    python3 Preprocessor/STT/deepgram_mic_vocab_test.py                     # live microphone test
    python3 Preprocessor/STT/deepgram_mic_vocab_test.py --no-keyterms       # same, without keyterm hints
    python3 Preprocessor/STT/deepgram_mic_vocab_test.py --test-corrections  # offline tests
    python3 Preprocessor/STT/deepgram_mic_vocab_test.py --correct "I am Shada"   # correct one sentence

On Ubuntu, if audio capture reports a PortAudio error: sudo apt install libportaudio2

How correction works
--------------------
- Vocabulary = every word in the data generators + the LLM's own vocabulary (~2,840 words).
- After "I'm" / "I am" / "my name is", the next word is matched against the name pools
  (FIRST_NAME_ALIASES holds known Deepgram mishearings), and the following word against surnames.
- Other words are fuzzy-corrected only if they are out of vocabulary, Deepgram's confidence in them
  was below LOW_CONFIDENCE (0.90), and exactly one close vocabulary word exists. Ambiguous words
  are left unchanged.

Privacy and cost
----------------
Microphone audio is streamed to Deepgram's cloud API. API usage may be billable.
