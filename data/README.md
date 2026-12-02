# Local OCR data

The study used [AI Hub dataset 523](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523), 커넥티드 항만을 위한 물류 인프라 데이터, led by Dongyang Systems. AI Hub describes JPG/PNG sources and annotations with capture direction and location, bounding polygon, class and optional transcription. Access is through AI Hub's application and approval workflow under the provider's terms.

The paper reports front-view crane imagery in the Container domain (31,161 source images and a 100-image randomly sampled test cohort). The legacy JSMA summary calls its cohort `Front_OK`. The membership and exact preselection filter could not be verified.

For clean inference, prepare a local `image,reference` CSV. Use an approved full image and a matching independent truth label. Image paths may be relative to the manifest directory. The pipeline uses the highest-scored retained detection, rotates wide crops, and converts images to grayscale before recognition.

For existing predictions, use a local `reference,prediction` CSV. An empty prediction counts as a miss. The repository contains no original annotations, photos, or real container codes.
