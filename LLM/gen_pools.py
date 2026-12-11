"""Pools used by generate_data.py. Everything here is real, distinct content (no padding variants)."""

# Real deployment names: always kept in the TRAIN split so the model can say them.
PRIORITY_NAMES = ["Shourya", "Rohit", "Satwik", "Pawan", "Vishnu", "Pradeep", "Tanishq", "Dhruv", "Kaushik"]
PRIORITY_SURNAMES = ["Sharma", "Joshi", "Monga", "Sapliga", "Nawandhar"]

_NAMES = """
Aamir Aarav Aarush Abhay Abhijeet Abhijit Abhimanyu Abhinav Abhishek Achal Adarsh Adhiraj Adish Aditya Adnan
Advait Advay Agastya Ahaan Ajay Ajinkya Ajit Akash Akhil Akhilesh Akshat Akshay Alok Amal Amar Amey Amit Amol
Anand Anant Anirban Anirudh Aniket Anil Anish Ankit Ankur Anmol Ansh Anshul Anshuman Anuj Anurag Apoorv Aradhya
Aravind Arav Arihant Arindam Arjit Arjun Arman Arnab Arnav Arpit Arun Arvind Aryan Aseem Ashish Ashok Ashutosh
Ashwath Ashwin Asif Atanu Atharv Atul Avinash Ayaan Ayush Badri Balaji Balram Bhanu Bharat Bhargav Bhaskar
Bhavesh Bhavin Bhuvan Bimal Biswajit Brijesh Chaitanya Chandan Chandresh Charan Chetan Chinmay Chirag Daksh
Danish Darshan Darshil Debashish Debjit Deepak Deepanshu Devansh Devendra Devesh Dhananjay Dhaval Dheeraj
Dhiraj Dhruv Dilip Dinakar Dinesh Dipankar Divij Divyansh Ekansh Eshaan Eshwar Faisal Faizan Farhan Firoz
Gagan Gagandeep Gajanan Ganapathy Ganesh Gaurang Gaurav Gautam Giridhar Girish Gokul Gopal Govind Gulshan
Gurmeet Gurpreet Hamza Hardik Harihar Harish Harjot Harman Harpreet Harsh Harshal Harshit Hemang Hemant
Hemanth Himanshu Hiren Hitesh Hrithik Hriday Imran Indrajit Irfan Ishaan Ishan Ishwar Jagan Jagdish Jai
Jaideep Jaidev Jainam Jaskaran Jaspreet Jaswinder Jatin Jayant Jayesh Jignesh Jishnu Jitendra Joydeep Junaid
Kabir Kailash Kalpesh Kalyan Kamal Kamalesh Kamaljit Kamlesh Kanishk Kapil Karan Karanvir Karthik Karthikeyan
Kartik Kashyap Kaushal Kaushik Kedar Keshav Ketan Kiran Kishan Kishore Krish Krishna Kshitij Kuldeep Kunal
Kunj Kushal Lakshay Lakshman Lalit Lingesh Lokesh Madhav Madhur Mahavir Mahendra Mahesh Manan Manas Manav
Mandar Manikandan Manish Manoj Manpreet Mayank Mayur Mihir Milind Mitesh Mithun Mohan Mohit Mohsin Mrinal
Mukesh Mukul Murali Muthu Nadeem Nagarajan Nagesh Naman Nandan Narendra Naresh Navdeep Navin Naveen Navneet
Nayan Neel Neeraj Nihal Nikhil Nikunj Nilesh Nimish Niraj Nirmal Nishant Nitin Nitish Omkar Padmanabhan
Pankaj Parag Paras Parin Parminder Partha Parth Pavan Pawan Phani Piyush Pradeep Pradyumna Prajwal Prabhakar
Prakash Pramod Pranav Pranay Pranith Prashant Prasad Prateek Pratik Pratyush Praveen Prem Prithvi Prosenjit
Pulkit Punit Puneet Purav Pushkar Rachit Raghav Raghavendra Raghu Raghuram Rahul Rajan Rajarshi Rajat Rajeev
Rajendra Rajesh Rajiv Rajkumar Rajveer Rakesh Rakshit Ramakrishnan Ramesh Randeep Ranjan Ranveer Rashid Ravi
Ravindra Ravneet Rehan Rishabh Rishi Rishit Ritesh Ritvik Rohan Rohit Rohith Rudra Rupesh Rushabh Sachin
Sagar Sahil Saket Samar Samarth Sameer Samir Sandeep Sanjay Sanjeev Sankalp Sanket Santosh Saravanan Sarthak
Sarvesh Sathwik Satish Satwik Satyam Saurabh Sayan Selvam Senthil Shailesh Shanmugam Shantanu Sharad
Shashank Shaurya Shiva Shivam Shlok Shourya Shravan Shreyas Shridhar Shubham Siddhant Siddharth Simranjit
Sivakumar Smit Soham Somesh Soumya Sourav Sparsh Sridhar Srijan Srikanth Srikar Srinivas Subhajit Subhash
Sudarshan Sudhakar Sudhir Suhas Sujay Sumanth Sumit Sundar Sundaram Sunil Suraj Suresh Surya Sushant
Swapnil Tanay Tanishq Tanmay Tanmoy Tapan Tariq Tarun Teja Tejas Tejinder Thiru Tilak Tirth Tirthankar Tuhin
Tushar Uday Udit Ujjwal Umesh Upendra Utkarsh Utpal Vaibhav Vansh Varun Vasant Vasudev Vatsal Vedant Venkat
Venkatesh Vibhor Vidit Vignesh Vijay Vijayendra Vikas Vikram Vikrant Vinay Vineet Vinod Vipul Viraj Viren
Vishal Vishnu Vishwanath Vishwas Vivaan Vivek Wasim Yagnesh Yash Yashas Yashwanth Yatin Yogendra Yogesh
Yuvraj Zafar Zaid Zubair Dhairya Kavish Ojas Pritam Ronak Shreyan Tanvir Vihaan Yug Zayn Ishit Jayaditya
Kiaan Lakshit Manthan Nakul Nishit Pranjal Rutvik Sanchit Taksh Vrajesh Yaswanth Aashish Abhiram Akshit
Arjav Chiranjeev Dhanush Eklavya Gaurish Harit Jivesh Kanav Lavesh Mayukh Nayan Pratham Raunak Sahaj Tathagat
""".split()

_SURNAMES = """
Sharma Verma Gupta Iyer Iyengar Nair Menon Pillai Reddy Naidu Rao Patel Shah Mehta Desai Joshi Kulkarni
Deshpande Patil Pawar Shinde Jadhav Gaikwad Bhosale Kale Chavan Sawant Bhat Hegde Shetty Kamath Pai Prabhu
Nayak Gowda Murthy Swamy Banerjee Chatterjee Mukherjee Bose Ghosh Das Dutta Sen Roy Sarkar Mondal Chakraborty
Bhattacharya Ganguly Biswas Saha Pal Mitra Singh Gill Sandhu Dhillon Grewal Sidhu Bajwa Chopra Malhotra
Khanna Kapoor Arora Bhatia Ahuja Sethi Taneja Mehra Saxena Mishra Tiwari Pandey Dubey Shukla Trivedi Dwivedi
Tripathi Yadav Chaudhary Thakur Rathore Chauhan Rajput Solanki Bhardwaj Sinha Jha Mahato Khan Ansari
Siddiqui Qureshi Sheikh Mirza Hussain Subramanian Krishnan Raman Natarajan Srinivasan Ramachandran
Narayanan Balasubramanian Chandrasekhar Ganesan Mahadevan Venkataraman Seshadri Raghavan Vaidyanathan
Gopalan Kannan Pandian Rane Parab Gawde Samant Fernandes Dhawan Kohli Tandon Bedi Misra Awasthi Agnihotri
Bansal Garg Goyal Mittal Jindal Agarwal Jain Goel Singhal Khandelwal Maheshwari Sood Suri Vohra Walia Oberoi
Bakshi Batra Bhalla Duggal Gandhi Kakkar Luthra Madan Nagpal Narula Puri Sachdeva Talwar Uppal Wadhwa Kaul
Raina Wani Mattoo Acharya Hazarika Barua Borah Saikia Thapa Kar Basu Majumdar Lahiri Sengupta Dasgupta
Pradhan Mohanty Panda Nanda Mahapatra Behera Tripathy Sahu Padhi Mallick Pattnaik Shenoy Pujari Kini
Poojary Bangera Rai Tendulkar Karnik Gokhale Apte Phadke Joglekar Kelkar Paranjpe Sathe Ranade Monga
Sapliga Nawandhar
""".split()

_dedup = lambda xs: list(dict.fromkeys(xs))
NAMES = _dedup(_NAMES)
_names_lc = {n.lower() for n in NAMES}
SURNAMES = [s for s in _dedup(_SURNAMES) if s.lower() not in _names_lc]

CITIES = _dedup("""Bengaluru Hyderabad Pune Chennai Delhi Mumbai Kolkata Ahmedabad Jaipur Kochi Coimbatore Lucknow
Chandigarh Indore Nagpur Bhubaneswar Guwahati Mysuru Visakhapatnam Noida Surat Vadodara Thiruvananthapuram
Vijayawada Patna Ranchi Dehradun Shimla Amritsar Jodhpur Udaipur Kanpur Prayagraj Mangaluru Tiruchirappalli
Madurai Salem Dhanbad Shillong Siliguri Gwalior Jabalpur Thane Nashik Warangal Tirunelveli Hubballi Belagavi
Davangere Aurangabad Kolhapur Solapur Ludhiana Jalandhar Patiala Haridwar Roorkee Varanasi Jamshedpur Raipur
Bilaspur Durgapur Ajmer Ujjain Panaji Puducherry Kozhikode Gurugram Faridabad Bhopal Rajkot Agra Meerut
Nellore Guntur Tirupati Kakinada Rourkela Cuttack Imphal Aizawl Agartala""".split())

COLLEGES = _dedup([
    "IIT Madras", "IIT Bombay", "IIT Kanpur", "IIT Delhi", "IIT Guwahati", "IIT Roorkee", "IIT Hyderabad",
    "IIT Bhubaneswar", "IIT Ropar", "IIT Mandi", "IIT Patna", "IIT Indore", "NIT Trichy", "NIT Surathkal",
    "NIT Warangal", "NIT Calicut", "NIT Rourkela", "NIT Silchar", "NIT Durgapur", "NIT Jaipur",
    "NIT Kurukshetra", "BITS Pilani", "VIT Vellore", "SRM University", "Manipal Institute of Technology",
    "PES University", "RV College of Engineering", "BMS College of Engineering",
    "MS Ramaiah Institute of Technology", "College of Engineering Pune", "Anna University",
    "Jadavpur University", "IIIT Hyderabad", "IIIT Bangalore", "IIIT Delhi", "Delhi Technological University",
    "Netaji Subhas University of Technology", "Thapar University", "Amrita University", "SASTRA University",
    "PSG College of Technology", "Thiagarajar College of Engineering", "Vishwakarma Institute of Technology",
    "Nirma University", "KIIT University", "Osmania University", "JNTU Hyderabad", "Chandigarh University",
    "Lovely Professional University", "UPES Dehradun", "BIT Mesra", "DAIICT", "LNMIIT",
    "Veermata Jijabai Technological Institute"])

# Student / graduate / hobbyist roles ONLY (nothing that implies a job outside NVIDIA, TI or Tesla).
STUDENT_ROLES = [
    "a final year electronics and communication engineering student",
    "a third year electrical and electronics engineering student",
    "a second year computer engineering student focused on hardware",
    "a final year mechatronics engineering student",
    "a pre final year robotics and automation student",
    "an MTech student in VLSI design",
    "an MTech student specialising in embedded systems",
    "a diploma student in electronics engineering",
    "a fresh graduate in electronics engineering",
    "a recent graduate in electrical engineering looking for an embedded systems role",
    "a self taught embedded developer",
    "an electronics hobbyist who builds robots in my free time",
    "a final year VLSI student",
    "a BTech student in instrumentation and control",
    "a final year computer science student interested in digital hardware",
    "a recent graduate in robotics engineering",
    "a final year embedded systems engineering student",
    "a BTech student specialising in robotics",
    "an electrical engineering graduate focused on motor drives",
    "a computer engineering student learning FPGA verification",
    "an embedded Linux learner",
    "a robotics and perception engineering student",
    "a digital electronics student interested in ASIC design",
    "a recent graduate focused on IoT devices",
    "a control systems student building autonomous robots",
    "a student researcher in edge AI",
    "an electronics engineering graduate focused on PCB design",
    "a student working on real time embedded software",
    "a mechatronics graduate focused on automation",
    "a digital design learner practising SystemVerilog",
    "a computer science student working with microcontrollers",
    "an electronics student interested in semiconductor testing",
    "a BTech student specialising in embedded systems",
    "a third year instrumentation student working with sensors",
    "a robotics club member responsible for embedded control",
    "an electronics graduate interested in automotive systems",
    "a student exploring digital signal processing",
    "a recent graduate preparing for a career in test automation",
    "a student learning FPGA based signal processing",
    "an electrical engineering student focused on power electronics",
]

OPENERS = [
    "Hi, my name is {n}.", "Hello, I am {n}.", "Hello, my name is {n}.", "Good morning, I am {n}.",
    "Namaste, I am {n}.", "Hi, I'm {n}.", "Hello sir, this is {n}.", "Good afternoon, my name is {n}.",
    "Hello, I'm {n}.", "Hi there, I am {n}.", "Hello, I am {n}, and I am glad to be here.",
    "Good day, my name is {n}.", "Hi there, my name is {n}; thank you for having me.",
    "Namaste, my name is {n}, and I am ready to begin.",
    "Good afternoon, I am {n}, and I look forward to our conversation.",
    "Hi, I am {n}; I would be happy to introduce myself.",
    "Hello, this is {n}. I appreciate the opportunity to interview.",
    "Good morning, I am {n}, with an interest in electronics and robotics.",
    "Hello, my name is {n}, and I enjoy building practical systems.",
]

# every template below MUST use its slot so the intro always mentions what the question asks about
PROJ_INTRO = [
    "I recently {p}.", "My main project so far is that I {p}.", "In my free time I {p}.", "Recently I {p}.",
    "One thing I am proud of is that I {p}.", "Last year I {p}.", "Last semester I {p}.",
    "For a personal project I {p}.", "Over a few weekends I {p}.", "A project I enjoyed was when I {p}.",
]
SIDE_INTRO = ["Outside work, I {p}.", "In my free time I {p}.", "As a side project I {p}.",
              "On weekends I {p}.", "Apart from my regular work, I {p}."]
INTEREST_INTRO = [
    "I am very interested in {i}.", "I am passionate about {i} and I want to build a career in it.",
    "My main area of interest is {i}.", "I want to work in the field of {i}.", "I am currently learning {i}.",
    "I keep exploring {i} through small experiments.", "I would like to specialise in {i}.",
]
FILLER = [  # extra hobby/context sentences that do not change what the question is about
    "I enjoy reading datasheets in my free time.", "I like repairing small electronics.",
    "I often help friends debug their circuits.", "I keep a small lab bench at home.",
    "I enjoy soldering and rework.", "I follow open source hardware projects.",
]

Q1_JOB = [
    "What was your main responsibility in the {team} team at {c}?",
    "Can you tell me more about your work on {team} at {c}?",
    "What was the most interesting problem you worked on at {c}?",
    "What did your daily work look like as {role} at {c}?",
    "Which technical decision had the greatest impact on your work with {team} at {c}?",
    "How did you measure the quality of your contribution to {team} at {c}?",
    "What tools did you use most often as {role} at {c}?",
    "Can you describe a difficult debugging task you handled at {c}?",
    "How did your team review and validate changes at {c}?",
    "What did you learn from a design review with {team} at {c}?",
    "How did you coordinate testing with other engineers at {c}?",
    "Which constraints shaped the solution you developed at {c}?",
]
Q1_INTERN = [
    "What did you work on during your internship at {c}?",
    "What was your main task in the {team} team during your internship?",
    "What was the most interesting thing you learned during your internship at {c}?",
    "What did you learn about engineering workflows during your internship at {c}?",
    "How did you verify the result of your internship task with the {team} team?",
    "Which lab tools or development tools did you use during your internship at {c}?",
    "How did you handle feedback on your work during the internship?",
    "Can you describe a bug or test failure you investigated during your internship at {c}?",
    "What technical skill improved most during your internship at {c}?",
]
Q1_PROJ = [
    "Can you tell me more about your {noun}?", "How did you go about building your {noun}?",
    "What part of your {noun} are you most proud of?", "Can you walk me through how your {noun} works?",
    "What was the most challenging part of building your {noun}?",
    "How did you define the requirements for your {noun} before building it?",
    "What measurements did you use to evaluate your {noun}?", "How did you choose components for your {noun}?",
    "What would you change in the next revision of your {noun}?",
    "How did you test the failure cases of your {noun}?",
    "Which part of your {noun} required the most iteration?",
    "How did you document the design decisions for your {noun}?",
]
Q1_INTEREST = [
    "What got you interested in {i}?", "Why did you choose to focus on {i}?",
    "How did you first get started with {i}?", "What attracts you the most to {i}?",
    "Which practical experiment helped you understand {i}?",
    "What is one misconception beginners have about {i}?",
    "How would you apply {i} to a real hardware product?",
    "Which concept in {i} took you the longest to understand?",
    "What resource or tool helped you practise {i}?",
    "How do you keep track of what you learn about {i}?",
]
GREETS = [
    "Nice to meet you, {n}.", "Thank you, {n}.", "Welcome, {n}.", "Great to meet you, {n}.",
    "Thanks for the introduction, {n}.", "It is good to have you here, {n}.", "Pleasure to meet you, {n}.",
    "I appreciate the introduction, {n}.", "Thanks for joining today, {n}.", "Glad you could make it, {n}.",
    "Thank you for taking the time to speak, {n}.", "Thanks for being here, {n}.",
    "It is nice to speak with you, {n}.", "Thank you for walking me through your background, {n}.",
    "That is helpful context, {n}.",
]
A_PREFIX = ["", "", "", "", "Well, ", "Actually, ", "Mostly, ", "So, ", "Basically, ", "To start with, ",
            "From my experience, ", "In that project, ", "During testing, ", "At the design stage, ",
            "In the final revision, "]
A_SUFFIX = ["", "", "", "", " It was a great learning experience.", " I learned a lot from it.",
            " I enjoyed that part a lot.", " I also wrote down the test conditions so the result could be repeated.",
            " I checked the result against the datasheet and a reference measurement.",
            " That helped me make the design easier to maintain.",
            " I would verify the same behavior again on a second board.",
            " I documented the trade-offs for the next design review.",
            " I tested both normal operation and fault conditions.",
            " I kept the change small so its effect was easier to measure.",
            " I used the results to decide what to improve next."]

# used for answers about learning interests (no "final revision" / "second board" wording)
A_PREFIX_SOFT = ["", "", "", "", "Well, ", "Actually, ", "Mostly, ", "So, ", "Basically, ", "To start with, ",
                 "From my experience, "]
A_SUFFIX_SOFT = ["", "", "", "", " It was a great learning experience.", " I learned a lot from it.",
                 " I enjoy that part a lot.", " I keep practising it whenever I get time."]


# ---- fallback for projects / interests the model has never seen. In training data the unknown words are random
# "zq..." strings (each occurs once, so they become <unk>), and the matching question is deliberately generic.
NOVEL_HEADS = ["robot", "system", "device", "machine", "controller", "board", "module", "circuit", "vehicle",
               "tracker", "monitor", "sensor"]
NOVEL_PROJECT_ITEMS = [
    ("The hardest part was getting the hardware and the software to work together reliably.",
     ["How did you debug the problems between the hardware and the software?", "Which tools helped you find those problems?"]),
    ("I tested it step by step and fixed the problems one at a time.",
     ["How did you decide which problem to fix first?", "How did you know that each fix really worked?"]),
    ("I had to choose the sensors and the controller carefully because of the cost.",
     ["How did you choose the controller for the project?", "How did you balance the cost and the performance?"]),
    ("Power supply noise caused strange behaviour, and I fixed it with better filtering.",
     ["How did you find out that the power supply was the problem?", "Which filtering did you add to the power supply?"]),
    ("I wrote the control code in small modules and tested each one on its own.",
     ["How did you test each module on its own?", "How did you combine the modules in the end?"]),
    ("I compared the results with my expectations and repeated the tests several times.",
     ["What results did you measure during the tests?", "How did you make the tests repeatable?"]),
    ("The first prototype did not work, so I redesigned the wiring and the layout.",
     ["What went wrong in the first prototype?", "What did you change in the second version?"]),
    ("I worked on it with a small team and divided the hardware and software tasks.",
     ["How did you divide the tasks in your team?", "How did you handle disagreements about the design?"]),
]
NOVEL_INTEREST_Q = ["What got you interested in this field?", "Why did you choose to focus on this area?",
                    "How did you first get started in this area?", "What attracts you the most to this field?",
                    "Which practical experiment helped you understand this area?"]
NOVEL_INTEREST_ITEMS = [
    ("I started with small experiments and kept building on them.",
     ["Which experiment taught you the most?", "What was the hardest concept to understand?"]),
    ("I learn mostly from online courses and from building small projects.",
     ["Which course or resource helped you the most?", "Which small project taught you the most?"]),
    ("I enjoy it because it connects theory with real hardware.",
     ["Which theory topic became clear after building something?", "How do you test your understanding with real hardware?"]),
    ("I want to work on it professionally after I graduate.",
     ["What kind of role would you like to have in this area?", "Which skills do you still want to learn?"]),
]
