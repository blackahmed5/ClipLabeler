# Project-Local Storage and Sample Inventory

Date: 2026-12-01

## Persistent layout

The application resolves persistent paths from the repository/package location,
not the current working directory or a user profile:

| Purpose | Project-local path |
|---|---|
| Active database | `data/clip_labeler.sqlite3` |
| Exact pre-migration database backup | `data/backups/clip_labeler_pre_project_relocation.sqlite3` |
| Settings | `config/settings.ini` |
| Application log | `logs/clip_labeler.log` |
| Managed temporary work | `temp/` |
| Project video samples | `samples/` |
| Existing legacy export | `exports/legacy/fuck_pussy-panty_slut_home_386272-388774.webm` |
| Model registry and checkpoints | `models/` |

The model-owned managed dataset roots remain separate:
`models/datasets/yolo_action_event/` and
`models/datasets/action_group_classifier/`. Both were empty of training
samples. No dataset was copied, rebuilt, or manufactured. The database has one
draft training-dataset metadata record but zero versions, labels, or examples.

## Sample inventory

Programmatic discovery returned all 20 supported project videos; all are
project-local MP4 files totaling 6,074,159,897 bytes. Each sample was
rehashed, and OpenCV opened it and read the first, midpoint, and final frames.
Some videos emitted OpenCV `wrong sample count` warnings, but all requested
frame reads succeeded. A corrupt supported-extension file was rejected with a
clear `MediaError`; unsupported file extensions are excluded from discovery.

| File | Bytes | SHA-256 |
|---|---:|---|
| `A Completely Naked Bailey Brooke Demands a much Deeper Connection from her Masseur’s Thick Cock - Pornhub.com.mp4` | 198,290,040 | `05c40b423917dec2307e598f41be3dc6e28b67e9bed89ec7fa3cd45720f8067e` |
| `Big Ass Stepdaughter Gets Pounded like a Whore! ~ Full Movie (FREE) - Pornhub.com.mp4` | 552,470,024 | `a977679f980c67c2ebb93f783e9c8ebdc7d210a1d1d264df3834a2df9d0dbfec` |
| `Big Tits and Ass Latina Lilly Hall Oils up for a Cock Ride and Deep Doggystyle Dicking Live on Cam - Pornhub.com.mp4` | 150,275,695 | `f952c86265b695f8b19928bec980a23428c3b80fee72e2c68e227b93513c2d12` |
| `Busty Wife's Big Dick Thanksgiving Surprise Stuffing - Lilly Hall - TouchMyWife - Pornhub.com.mp4` | 521,589,246 | `5f27241803914b4791feb867665d3efb66e7dccb044347955951a6171a58dc42` |
| `Curvy Teacher Valentina Nappi Gets Fucked by three Students in a Classroom - FreeUse Fantasy - Pornhub.com.mp4` | 154,789,019 | `779291791b21161306138c8aadf509f475ccd24ac0856f6c121561ffe7f3d836` |
| `Dirty LP Officers make Desperate Stepdaddy Stick his Finger in his Shoplifter Stepdaughter's Pussy - Pornhub.com.mp4` | 257,203,565 | `a0bd30289e4cdf1af8a8200b7fb49078cef9df03e05aaafa81fd2d96d2290799` |
| `FOOTSIE BABES - Sexy Babe Valentina Nappi Gets her Pussy Pounded right on the Office Desk - Pornhub.com.mp4` | 131,042,915 | `b59da9efb83c0f8513f0cf1afa3f838fdb6c1e1c343ba2f5b2435497c13f3013` |
| `Full Video - Hijab Hookup - Middle-Eastern Stepmom Suspected Her Husband Is Cheating Fucks Her Stepson As Payback.mp4` | 222,493,470 | `8fb4b41b7e55769e1858a28407755060fff2947f8789ec5b71ee5f32124d9aa4` |
| `Full Video - Lilly Hall In Horny For a Real Big Dick Sparring Partner In Kickboxing - TeamSkeet Workouts.mp4` | 635,125,447 | `2cb981cc44d4c5cf42cbd751e1c6c80c3f24b6f613d80e2fd77e0d370fef7e9c` |
| `Full Video - Step Bro Caught Latina Step Sister Sahily Sweet Masturbating In The Kitchen Full Movie - SisLovesMe.mp4` | 201,599,852 | `e5b8c4a804f3b423e078943b2941256271ffeafa845599af22771d3e99bd0139` |
| `Full Video - TeamSkeet - Naughty Chick Lilly Hall Having A Lot Of Fun Getting Her Ass Fuck.mp4` | 698,278,950 | `9e4ca1fc2efee885b00a0b045f4efe1628e3fde98913cfb471baadf2dc90632a` |
| `GIRLSWAY - Horny Gianna Dior and Candice dare Fuck their Taxi Driver Lilly Hall - Pornhub.com.mp4` | 156,475,579 | `f2abfc3a285485ccde81cf728441ba04bf2266cd530ee9bba50e7b9beb8a46bc` |
| `Hot Teacher Fuckes Petite Intern - Macy Meadows, Lilly Hall - GirlfriendsFilms - Pornhub.com.mp4` | 14,645,903 | `0fa4a5f5283ca1a96c2bfa73ac8bbc636859f6d057d49e3fa78b81262814a090` |
| `Lilly Hall & Freya Von Doom - my Girlfriend’s Stepmom is a Cop. Freeuse behind Bars! - Pornhub.com.mp4` | 195,999,955 | `5181a320596f3d3710108a04204b42196704bc10622d4160dc0177a985930ffc` |
| `MILFED - Irresistible Lilly Hall Surrenders to her Wildest Desires with two Hard Cocks at once - Pornhub.com.mp4` | 733,900,316 | `d52f994d997c8c66c87e6bf0369541efab95efde0403abca8d822528e2d598af` |
| `Sexy Nurse Kenzie Reeves Wildly Heals Naturally Stacked Patient Bailey Brooke with her Wet Pussy.mp4` | 187,178,896 | `b1ac54366aac8a6e79f4c20060ae977d3c1f0fc847ed8ca14ad683fb2fa7642c` |
| `StepMilf Lauren Phillips & Lilly Hall DOUBLE TEAM Stepbro to get World Series Tickets - S9-E5 - Pornhub.com.mp4` | 252,022,134 | `43633b3197b85ecb8ca2bcdff8162ec165dcd1ecb85107a913fcc9b08c74f3b9` |
| `Street Food And Steet Fuck - HQporner.com.mp4` | 251,241,904 | `f52e5820798c379bd75421f1807e4a181d8f8940a3dde411a783c0ae69495a18` |
| `Teacher Cums inside Horny Student - Lilly Hall - Brad Newman - Pornhub.com.mp4` | 310,975,942 | `0bde4f96416bc1b877e2d5e104b472b9ff612dcf86ac69304bbbd2164f56aea9` |
| `Whenever someone Touches her Eyes, she becomes Super Horny and Lets anyone Freeuse Her! - Pornhub.com.mp4` | 248,561,045 | `b77b43955843d20e4f200956e17d5abecad68e044ec046bf720f5f3bc850d411` |

The import dialog now opens `samples/` first. The user can still select a video
from any other location.
