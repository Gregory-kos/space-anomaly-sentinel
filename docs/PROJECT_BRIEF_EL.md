# Space Anomaly Sentinel

## Σύντομη περιγραφή

Το Space Anomaly Sentinel είναι ένα project ανίχνευσης ανωμαλιών σε χρονοσειρές τηλεμετρίας για διαστημικές αποστολές. Αναλύει συνεχόμενα σήματα από συστήματα όπως ισχύς, θερμικός έλεγχος, τροχοί αντίδρασης, επικοινωνίες και υποστήριξη ζωής, και εντοπίζει ύποπτα γεγονότα πριν εξελιχθούν σε κρίσιμη βλάβη.

## Πραγματικό πρόβλημα

Ένα rover στον Άρη ή ένας δορυφόρος σε τροχιά στέλνει χιλιάδες μετρήσεις προς τη Γη. Οι μηχανικοί δεν μπορούν να ελέγχουν κάθε κανάλι χειροκίνητα. Επιπλέον, σε αποστολές βαθιού διαστήματος υπάρχει καθυστέρηση επικοινωνίας, άρα η έγκαιρη διάγνωση είναι σημαντική.

Η ανίχνευση ανωμαλιών σε χρονοσειρές μπορεί να λειτουργήσει σαν σύστημα early warning:

- εντοπίζει ξαφνικά spikes,
- βρίσκει αργά drifts που δεν φαίνονται εύκολα,
- ομαδοποιεί πολλά abnormal samples σε ένα mission event,
- δείχνει ποιο subsystem είναι πιθανότερα υπεύθυνο.

## Πώς λειτουργεί

Το πρώτο prototype χρησιμοποιεί interpretable στατιστική προσέγγιση:

1. Υπολογίζει rolling median και median absolute deviation για κάθε κανάλι.
2. Μετατρέπει τις αποκλίσεις σε robust anomaly scores.
3. Προσθέτει rate-of-change score για ξαφνικές αλλαγές.
4. Προσθέτει level-shift score για αργά drifts.
5. Ομαδοποιεί τις ανωμαλίες σε γεγονότα με start, end, duration και primary channel.

Η επιλογή interpretable detector είναι σκόπιμη: σε διαστημικές αποστολές δεν αρκεί να πεις “το AI το βρήκε”. Πρέπει να εξηγήσεις ποιο σήμα άλλαξε και γιατί το alert έχει νόημα.

## Demo σενάριο

Το demo προσομοιώνει 6 κανάλια τηλεμετρίας:

- battery voltage
- bus current
- thermal panel temperature
- reaction wheel RPM
- communication packet loss
- CO2 scrubber pressure drop

Τα injected anomaly events είναι:

- power bus transient,
- thermal runaway drift,
- reaction wheel spike,
- high-gain antenna dropout,
- life-support filter clog.

## Σύνδεση με πραγματικά NASA δεδομένα

Το project μπορεί να επεκταθεί στο δημόσιο NASA/JPL SMAP και MSL Curiosity anomaly dataset, που χρησιμοποιήθηκε στην εργασία “Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding”.

Χρήσιμες πηγές:

- https://github.com/khundman/telemanom
- https://science.nasa.gov/mission/smap/
- https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

## Γιατί είναι καλό project για διαγωνισμό

Το project είναι ρεαλιστικό επειδή συνδέει data science, time-series analysis και space operations. Δεν είναι απλώς ένα generic ML demo. Έχει σαφή χρήση σε:

- autonomous rover monitoring,
- satellite health management,
- life-support monitoring,
- ground control alert triage,
- predictive maintenance για διαστημικά συστήματα.

## Επόμενα βήματα

- Ingestion πραγματικού SMAP/MSL dataset.
- LSTM ή transformer forecasting baseline.
- Live streaming simulator.
- Explainability panel για κάθε alert.
- Risk score ανά subsystem.
- Σύγκριση statistical detector με deep learning detector.
