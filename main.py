from startup import *

wakeword = WakeWord()
wakewordcheck = wakeword.listen_wakeword()

if wakewordcheck == True:
    pass
