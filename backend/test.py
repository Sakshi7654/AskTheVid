from youtube_transcript_api import YouTubeTranscriptApi

video_id = "p6TfsCYWzaE"
transcript = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"])

for s in list(transcript)[:10]:  # first 10 lines
    print(round(s.start), s.text)  # s.start is the second at which the line is spoken