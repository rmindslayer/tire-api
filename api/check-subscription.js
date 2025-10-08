const stripe = require('stripe')(process.env.STRIPE_SECRET_KEY);

module.exports = async (req, res) => {
    res.setHeader('Access-Control-Allow-Origin', 'https://ai-video-generator-4650d.web.app');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  
  if (req.method === 'OPTIONS') {
    return res.status(200).end();
  }

  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method not allowed' });
  }

  try {
    const { email } = req.body;
    
    if (!email) {
      return res.status(400).json({ error: 'Email required' });
    }

    // Find customer by email
    const customers = await stripe.customers.list({
      email: email,
      limit: 1
    });
    
    if (customers.data.length === 0) {
      return res.status(200).json({ 
        hasSubscription: false,
        message: 'No subscription found'
      });
    }
    
    // Check for active subscriptions
    const subscriptions = await stripe.subscriptions.list({
      customer: customers.data[0].id,
      status: 'active',
      limit: 10
    });
    
    if (subscriptions.data.length > 0) {
      const sub = subscriptions.data[0];
      return res.status(200).json({
        hasSubscription: true,
        plan: sub.items.data[0].price.id,
        status: sub.status,
        currentPeriodEnd: sub.current_period_end
      });
    }
    
    return res.status(200).json({ 
      hasSubscription: false,
      message: 'No active subscription'
    });
    
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
};